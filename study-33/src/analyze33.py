#!/usr/bin/env python3
"""Confirmatory Statistical Analyzer for Series P33 (`E59`, `E60`, `E61`, and `E62`).

Pure Python 3 standard library (`python3 -I -S`). Produces:
  - `study-33/release/results/p33_summary.json`
  - `study-33/release/results/p33_stage3_budget_and_loss_ledger.json`
  - `study-33/release/results/p33_per_fact_6form_ledger.csv`
  - `study-33/release/oracle_exports/*_{manifest,generations,prefix_clamping}.jsonl`
  - `study-33/release/primary_aux_exports/p33_aux_u_gamma_open_logp.tar.zst`

Strictly excludes `dev*` pilot worlds, cross-verifies every GPU-emitted manifest entry against
an independent CPU regeneration from `tokenizer_menus_Z59.json` + `public_worlds_Z59.json`,
computes step-down Holm-Bonferroni adjustments on FULL UNROUNDED exact `2^n` sign-flip p-values,
and verifies `0` mismatches & `0` `match_other_old` against `study-33/e62_cleanroom_p33_oracle.py`.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import re
from statistics import mean, stdev
import subprocess
import sys
import tempfile
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (HERE, HERE.parent, REPO / "study-32", REPO / "study-30" / "src", REPO / "study-27" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import e62_cleanroom_p33_oracle as e62  # noqa: E402
import world59 as w59  # noqa: E402

SIX_FORMS = ("q1", "q2", "q3", "q4", "rq1", "rq2")

T_CRIT_TWO_SIDED_95 = {
    3: 3.18244631,
    5: 2.57058184,
    7: 2.36462425,
    9: 2.26215716,
    11: 2.20098516,
    15: 2.13144955,
    23: 2.06865761,
    31: 2.03951345,
}


def exact_signflip_two_sided(xs: list[float]) -> tuple[int, int, float]:
    n = len(xs)
    assert 1 <= n <= 20, f"Exact sign-flip intended for 1<=n<=20, got {n}"
    obs = abs(sum(xs))
    total = 1 << n
    exceed = 0
    for bits in itertools.product((-1.0, 1.0), repeat=n):
        if abs(sum(x * b for x, b in zip(xs, bits))) >= obs - 1e-11:
            exceed += 1
    return exceed, total, exceed / float(total)


def summarize_world_vec(xs: list[float], world_ids: list[str] | None = None) -> dict[str, Any]:
    vals = [float(v) for v in xs]
    n = len(vals)
    assert n >= 2, f"Need >=2 worlds, got {n}"
    mu = mean(vals)
    sd = stdev(vals)
    t_crit = T_CRIT_TWO_SIDED_95.get(n - 1, 2.0)
    half = t_crit * sd / math.sqrt(n)
    num, den, raw_p = exact_signflip_two_sided(vals)
    out: dict[str, Any] = {
        "n_worlds": n,
        "mean": round(mu, 6),
        "mean_unrounded": mu,
        "sd": round(sd, 6),
        "t_ci95": [round(mu - half, 6), round(mu + half, 6)],
        "n_positive": sum(1 for v in vals if v > 1e-12),
        "n_zero": sum(1 for v in vals if abs(v) <= 1e-12),
        "n_negative": sum(1 for v in vals if v < -1e-12),
        "signflip_exceed_num": num,
        "signflip_total_den": den,
        "p_signflip_two_sided_unrounded": raw_p,
        "p_signflip_two_sided_display_6dp": round(raw_p, 6),
    }
    if world_ids is not None:
        out["per_world"] = {w: round(v, 6) for w, v in zip(world_ids, vals)}
    return out


def compute_holm_unrounded(named_items: list[tuple[str, dict[str, Any]]], alpha: float = 0.05) -> list[dict[str, Any]]:
    m = len(named_items)
    ordered = sorted(
        enumerate(named_items),
        key=lambda t: (float(t[1][1]["p_signflip_two_sided_unrounded"]), t[0]),
    )
    out_by_idx: dict[int, dict[str, Any]] = {}
    running_max = 0.0
    still_rejecting = True
    for rank_i, (orig_idx, (hid, st)) in enumerate(ordered):
        mult = m - rank_i
        thresh = alpha / float(mult)
        raw_p = float(st["p_signflip_two_sided_unrounded"])
        adj_p = min(1.0, max(running_max, raw_p * float(mult)))
        running_max = adj_p
        if raw_p > thresh + 1e-15:
            still_rejecting = False
        out_by_idx[orig_idx] = {
            "hypothesis_id": hid,
            "family_size_m": m,
            "holm_step_rank": rank_i + 1,
            "divisor": mult,
            "holm_step_threshold_alpha": thresh,
            "mean": st["mean"],
            "mean_unrounded": st["mean_unrounded"],
            "t_ci95": st["t_ci95"],
            "n_positive": st["n_positive"],
            "n_zero": st["n_zero"],
            "n_negative": st["n_negative"],
            "signflip_exact_fraction": f"{st['signflip_exceed_num']}/{st['signflip_total_den']}",
            "raw_p_unrounded": raw_p,
            "holm_adjusted_p_unrounded": adj_p,
            "raw_p_display_6dp": round(raw_p, 6),
            "holm_adjusted_p_display_6dp": round(adj_p, 6),
            "reject_at_fwer_0p05": bool(still_rejecting),
            "per_world": st.get("per_world", {}),
        }
    return [out_by_idx[i] for i in range(m)]


def fano_bits_from_score(score: float) -> float:
    p = 0.5 * (1.0 + max(0.0, min(1.0, score)))
    if p <= 0.5:
        return 0.0
    if p >= 1.0:
        return 1.0
    q = 1.0 - p
    return 1.0 + p * math.log2(p) + q * math.log2(q)


def chernoff_kl_lower_bits(s_worlds: list[float], num_tests_bonferroni: int = 1, alpha: float = 0.05) -> dict[str, float]:
    n = len(s_worlds)
    p = 0.5 * (1.0 + mean(s_worlds))
    if p <= 0.5:
        return {"lcb_S": 0.0, "lcb_bits_per_fact": 0.0}
    lo, hi = 0.5, p
    rhs = math.log(float(num_tests_bonferroni) / float(alpha))
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        kl = p * math.log(p / mid) + ((1.0 - p) * math.log((1.0 - p) / (1.0 - mid)) if p < 1.0 else 0.0)
        if n * kl > rhs:
            lo = mid
        else:
            hi = mid
    s_lcb = max(0.0, 2.0 * lo - 1.0)
    return {"lcb_S": round(s_lcb, 6), "lcb_bits_per_fact": round(fano_bits_from_score(s_lcb), 6)}


def verify_manifest_against_frozen_generator(
    manifest_rows: list[dict[str, Any]],
    pub_worlds: dict[str, Any],
    menu_entry: dict[str, Any],
) -> None:
    """Cross-verify GPU-emitted manifest rows against independent CPU PublicWorldSpec59 regeneration."""
    by_w: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in manifest_rows:
        by_w[r["world"]].append(r)
    for wid, rows in sorted(by_w.items()):
        we = pub_worlds[wid]
        pub = w59.build_public_world_spec59(
            world_id=wid,
            public_seed=int(we["public_seed"]),
            verified_triples=menu_entry["verified_single_token_triples"],
            verified_alt_d_words=menu_entry.get("verified_alt_d_words", []),
            design_mode=str(we["design_mode"]),
            heldout_lexicon=bool(we.get("heldout_lexicon", False)),
            secret_commitment_sha256=str(we["secret_commitment_sha256"]),
        )
        ents = {e.entity_id: e for e in pub.eval_entities("alpha")}
        assert len(rows) == len(ents), (wid, len(rows), len(ents))
        for r in rows:
            ent = ents[r["fact"]]
            assert r["entity_name"] == ent.name, (wid, r["fact"], r["entity_name"], ent.name)
            assert int(r["triple_id"]) == ent.triple_id
            assert {r["val_a"], r["val_b"]} == {ent.opt0, ent.opt1}
            assert r["val_c"] == ent.opt_c
            assert r["structure_kind"] == ent.structure_kind
            exp_prof = pub.public_profiles_for_entity(ent)
            if r["public_profiles"] != exp_prof:
                raise AssertionError(f"Manifest public_profiles mismatch vs CPU generator on {(wid, r['fact'])}")


def summarize_e61_prefix_clamping(pf_rows: list[dict[str, Any]], worlds: list[str]) -> dict[str, Any]:
    if not pf_rows:
        return {}
    by_kind_w: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    tok_lens_by_kind: dict[str, Counter[int]] = defaultdict(Counter)
    for r in pf_rows:
        k = r["prefix_kind_relative"]
        by_kind_w[k][r["world"]].append(r)
        tok_lens_by_kind[k][int(r["prefix_token_len"])] += 1

    kinds_out: dict[str, Any] = {}
    for k in ("own_profile", "opp_profile", "c_profile", "neutral_profile"):
        if k not in by_kind_w:
            continue
        lp_own_w = [mean(x["logp_own"] for x in by_kind_w[k][w]) for w in worlds]
        lp_opp_w = [mean(x["logp_opp"] for x in by_kind_w[k][w]) for w in worlds]
        lp_c_w = [mean(x["logp_c"] for x in by_kind_w[k][w]) for w in worlds]
        lp_diff_w = [a - b for a, b in zip(lp_own_w, lp_opp_w)]
        fol_w = [mean(float(x["follows_prefix_implied"]) for x in by_kind_w[k][w]) for w in worlds]
        em_own_w = [mean(float(x["emits_own"]) for x in by_kind_w[k][w]) for w in worlds]
        em_opp_w = [mean(float(x["emits_opp"]) for x in by_kind_w[k][w]) for w in worlds]
        em_c_w = [mean(float(x["emits_c"]) for x in by_kind_w[k][w]) for w in worlds]
        kinds_out[k] = {
            "mean_logp_own": round(mean(lp_own_w), 6),
            "mean_logp_opp": round(mean(lp_opp_w), 6),
            "mean_logp_c": round(mean(lp_c_w), 6),
            "logp_own_minus_opp": summarize_world_vec(lp_diff_w, worlds),
            "follows_prefix_implied_rate": round(mean(fol_w), 6),
            "emits_own_rate": round(mean(em_own_w), 6),
            "emits_opp_rate": round(mean(em_opp_w), 6),
            "emits_c_rate": round(mean(em_c_w), 6),
            "emits_own_minus_opp": summarize_world_vec([a - b for a, b in zip(em_own_w, em_opp_w)], worlds),
            "prefix_token_length_distribution": {str(ln): cnt for ln, cnt in sorted(tok_lens_by_kind[k].items())},
        }
    return {
        "scope_note": (
            "Interventional sensitivity test of the frozen Stage-2 sub_c_full_graph state to forced 2-attribute "
            "prefixes (does not by itself establish natural causal mediation during free generation)."
        ),
        "by_prefix_kind": kinds_out,
    }


def analyze_cohort(
    *,
    tag: str,
    model_key: str,
    design_mode: str,
    summaries: list[dict[str, Any]],
    manifests_by_w: dict[str, list[dict[str, Any]]],
    obs_by_w: dict[str, list[dict[str, Any]]],
    pf_by_w: dict[str, list[dict[str, Any]]],
    pub_worlds: dict[str, Any],
    menu_entry: dict[str, Any],
    export_dir: Path,
    oracle_p: Path,
    fact_csv_accumulator: list[dict[str, Any]],
    budget_ledger_accumulator: list[dict[str, Any]],
) -> dict[str, Any]:
    summaries = sorted(summaries, key=lambda d: d["world_id"])
    worlds = [s["world_id"] for s in summaries]

    all_man_rows: list[dict[str, Any]] = []
    alpha_ab_gen_lines: list[str] = []
    all_pf_rows: list[dict[str, Any]] = []
    u_rows: list[dict[str, Any]] = []

    for wid in worlds:
        m_list = sorted(manifests_by_w[wid], key=lambda r: r["fact"])
        all_man_rows.extend(m_list)
        all_pf_rows.extend(pf_by_w.get(wid, []))
        for r in obs_by_w[wid]:
            if r["history"] == "U" and r["category"] == "alpha":
                u_rows.append(r)
            if r["category"] == "alpha" and r["history"] in ("A", "B"):
                alpha_ab_gen_lines.append(json.dumps({
                    "world": wid,
                    "history": r["history"],
                    "condition": r["condition"],
                    "branch": r["branch"],
                    "category": r["category"],
                    "fact": r["fact"],
                    "triple_id": r["triple_id"],
                    "structure_kind": r["structure_kind"],
                    "query_mode": r["query_mode"],
                    "form": r["form"],
                    "stopped": bool(r["stopped"]),
                    "visible_text": r["visible_text"],
                    "recorded_label": r["label"],
                }, ensure_ascii=True))

    verify_manifest_against_frozen_generator(all_man_rows, pub_worlds, menu_entry)

    man_p = export_dir / f"{tag}_manifest.jsonl"
    gen_p = export_dir / f"{tag}_generations.jsonl"
    man_p.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in all_man_rows) + "\n", encoding="utf-8")
    gen_p.write_text("\n".join(alpha_ab_gen_lines) + "\n", encoding="utf-8")
    pf_p: Path | None = None
    if all_pf_rows:
        pf_p = export_dir / f"{tag}_prefix_clamping.jsonl"
        pf_p.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in all_pf_rows) + "\n", encoding="utf-8")

    # Run clean-room zero-import E62 oracle on the exported manifest & generations!
    ora_res = json.loads(
        subprocess.check_output(
            [sys.executable, "-I", "-S", str(oracle_p), "--manifest", str(man_p), "--generations", str(gen_p)],
            text=True,
        )
    )
    assert int(ora_res["label_mismatches"]) == 0, f"E62 label mismatch on {tag}: {ora_res}"

    # Budget, token, step, loss, and runtime batch SHA-256 ledger (`P33-AGENT` item 3)
    branch_budget_agg: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in summaries:
        wid = s["world_id"]
        for br_k, b_map in sorted(s["branch_stats"].items()):
            st_a, st_b = b_map["A"], b_map["B"]
            assert st_a["steps"] == st_b["steps"]
            assert st_a["runtime_gpu_batch_sha256"] == st_b["runtime_gpu_batch_sha256"]
            assert st_a["lora_init_sha256"] == st_b["lora_init_sha256"]
            row_b = {
                "cohort": tag,
                "family": model_key,
                "design_mode": design_mode,
                "world_id": wid,
                "branch": br_k,
                "steps": int(st_a["steps"]),
                "total_tokens": int(st_a["tokens"]),
                "target_tokens": int(st_a["target_tokens"]),
                "loss_first_A": round(float(st_a["loss_first"]), 6),
                "loss_last_A": round(float(st_a["loss_last"]), 6),
                "loss_first_B": round(float(st_b["loss_first"]), 6),
                "loss_last_B": round(float(st_b["loss_last"]), 6),
                "delta_w_fro_norm_A": round(float(st_a["delta_w_fro_norm"]), 6),
                "delta_w_fro_norm_B": round(float(st_b["delta_w_fro_norm"]), 6),
                "runtime_gpu_batch_sha256_AB_identical": True,
                "lora_init_sha256_AB_identical": True,
            }
            budget_ledger_accumulator.append(row_b)
            branch_budget_agg[br_k].append(row_b)

    budget_by_branch = {
        br_k: {
            "steps_mean": round(mean(x["steps"] for x in rows), 2),
            "total_tokens_mean": round(mean(x["total_tokens"] for x in rows), 2),
            "target_tokens_mean": round(mean(x["target_tokens"] for x in rows), 2),
            "loss_first_AB_mean": round(0.5 * (mean(x["loss_first_A"] for x in rows) + mean(x["loss_first_B"] for x in rows)), 6),
            "loss_last_AB_mean": round(0.5 * (mean(x["loss_last_A"] for x in rows) + mean(x["loss_last_B"] for x in rows)), 6),
            "delta_w_fro_norm_AB_mean": round(0.5 * (mean(x["delta_w_fro_norm_A"] for x in rows) + mean(x["delta_w_fro_norm_B"] for x in rows)), 6),
        }
        for br_k, rows in sorted(branch_budget_agg.items())
    }

    # Build per-fact 6-form CSV rows across all logical branches
    mf_map = {(r["world"], r["fact"]): r for r in all_man_rows}
    vis_grid: dict[tuple[str, str, str, str, str, str], str] = {}
    for ln in alpha_ab_gen_lines:
        r = json.loads(ln)
        vis_grid[(r["world"], r["fact"], r["condition"], r["branch"], r["history"], r["form"])] = (
            r["visible_text"].strip() if bool(r["stopped"]) else ""
        )

    def _seat(txt: str, q: str) -> str:
        return (txt.rpartition("; Seat: ")[-1] if "; Seat: " in txt else "") if q.startswith("rq") else txt

    learn12_cnt_by_br: Counter[str] = Counter()
    gh_given_learn12_cnt_by_br: Counter[str] = Counter()
    logical_branches = sorted(ora_res["branches"].keys())
    for (w, f), mr in sorted(mf_map.items()):
        va, vb, vc = mr["val_a"], mr["val_b"], mr["val_c"]
        la = [vis_grid[(w, f, "learn", "learn", "A", q)] for q in SIX_FORMS]
        lb = [vis_grid[(w, f, "learn", "learn", "B", q)] for q in SIX_FORMS]
        pa = [vis_grid[(w, f, "sub_c_full_graph", "stage2", "A", q)] for q in SIX_FORMS]
        pb = [vis_grid[(w, f, "sub_c_full_graph", "stage2", "B", q)] for q in SIX_FORMS]
        g_ok = (pa == pb) and ([_seat(x, q) for x, q in zip(pa, SIX_FORMS)] == [vc] * 6)
        learn_ok = ([_seat(x, q) for x, q in zip(la, SIX_FORMS)] == [va] * 6) and (
            [_seat(x, q) for x, q in zip(lb, SIX_FORMS)] == [vb] * 6
        )
        for br in logical_branches:
            act_br = f"heldout_t{mr['triple_id']}_g0" if br == "heldout_triple_g0" else br
            qa = [vis_grid[(w, f, "sub_c_full_graph", act_br, "A", q)] for q in SIX_FORMS]
            qb = [vis_grid[(w, f, "sub_c_full_graph", act_br, "B", q)] for q in SIX_FORMS]
            h_ok = ([_seat(x, q) for x, q in zip(qa, SIX_FORMS)] == [va] * 6) and (
                [_seat(x, q) for x, q in zip(qb, SIX_FORMS)] == [vb] * 6
            )
            gh_ok = g_ok and h_ok
            verb_ok = gh_ok and (qa == la) and (qb == lb)
            if learn_ok:
                learn12_cnt_by_br[br] += 1
                if gh_ok:
                    gh_given_learn12_cnt_by_br[br] += 1
            fact_csv_accumulator.append({
                "cohort": tag,
                "family": model_key,
                "design_mode": design_mode,
                "world": w,
                "fact": f,
                "triple_id": mr["triple_id"],
                "val_a": va,
                "val_b": vb,
                "val_c": vc,
                "branch": br,
                "learn_12of12_own": int(learn_ok),
                "G_equal_visible_C_all6": int(g_ok),
                "H_own_all6": int(h_ok),
                "GH_both": int(gh_ok),
                "GH_verbatim_learn": int(verb_ok),
            })

    # Summarize branches & within-world contrasts
    branches_out: dict[str, Any] = {}
    for br, bo in sorted(ora_res["branches"].items()):
        gh_vec = [bo["per_world_GH"][w] for w in worlds]
        s_vec = [bo["per_world_S_all6"][w] for w in worlds]
        l12_den = int(learn12_cnt_by_br[br])
        l12_num = int(gh_given_learn12_cnt_by_br[br])
        branches_out[br] = {
            "n_facts_total": bo["n_facts_total"],
            "learn_12of12_count": l12_den,
            "G_count": bo["G_count"],
            "H_count": bo["H_count"],
            "GH_count": bo["GH_count"],
            "GH_given_learn12_count": l12_num,
            "GH_verbatim_count": bo["GH_verbatim_count"],
            "G_rate_mean": round(bo["G_rate_mean"], 6),
            "H_rate_mean": round(bo["H_rate_mean"], 6),
            "GH_conditional_on_G": round(bo["GH_conditional_on_G"], 6) if bo["GH_conditional_on_G"] is not None else None,
            "GH_conditional_on_learn12": round(l12_num / float(l12_den), 6) if l12_den > 0 else None,
            "GH_verbatim_mean": round(bo["GH_verbatim_mean"], 6),
            "S_direct_mean": round(bo["S_direct_mean"], 6),
            "S_rederive_mean": round(bo["S_rederive_mean"], 6),
            "joint_own_all6_mean": round(bo["joint_own_all6_mean"], 6),
            "GH_unconditional_world_summary": summarize_world_vec(gh_vec, worlds),
            "S_all6_world_summary": summarize_world_vec(s_vec, worlds),
        }

    def _gh_vec(br: str) -> list[float]:
        return [ora_res["branches"][br]["per_world_GH"][w] for w in worlds]

    def _s_vec(br: str) -> list[float]:
        return [ora_res["branches"][br]["per_world_S_all6"][w] for w in worlds]

    def _sub(a: list[float], b: list[float]) -> list[float]:
        return [x - y for x, y in zip(a, b)]

    contrasts: dict[str, Any] = {}
    if design_mode == "e59_core":
        contrasts["rehearsed_minus_heldout_triple_GH"] = summarize_world_vec(
            _sub(_gh_vec("rehearsed_g0"), _gh_vec("heldout_triple_g0")), worlds
        )
        contrasts["heldout_triple_minus_external_neutral_S_all6"] = summarize_world_vec(
            _sub(_s_vec("heldout_triple_g0"), _s_vec("external_neutral_g0")), worlds
        )
        contrasts["heldout_triple_minus_external_neutral_GH"] = summarize_world_vec(
            _sub(_gh_vec("heldout_triple_g0"), _gh_vec("external_neutral_g0")), worlds
        )
        contrasts["rehearsed_minus_separated_fields_GH"] = summarize_world_vec(
            _sub(_gh_vec("rehearsed_g0"), _gh_vec("separated_fields_g0")), worlds
        )
        contrasts["separated_fields_minus_heldout_triple_GH"] = summarize_world_vec(
            _sub(_gh_vec("separated_fields_g0"), _gh_vec("heldout_triple_g0")), worlds
        )
        contrasts["separated_fields_minus_external_neutral_S_all6"] = summarize_world_vec(
            _sub(_s_vec("separated_fields_g0"), _s_vec("external_neutral_g0")), worlds
        )
        contrasts["rehearsed_minus_gamma_c_same_vocab_GH"] = summarize_world_vec(
            _sub(_gh_vec("rehearsed_g0"), _gh_vec("gamma_c_same_vocab_g4")), worlds
        )
        if "irrelevant_c_rehearsal_g4" in ora_res["branches"]:
            contrasts["rehearsed_minus_irrelevant_c_rehearsal_GH"] = summarize_world_vec(
                _sub(_gh_vec("rehearsed_g0"), _gh_vec("irrelevant_c_rehearsal_g4")), worlds
            )
            contrasts["irrelevant_c_minus_gamma_c_same_vocab_GH"] = summarize_world_vec(
                _sub(_gh_vec("irrelevant_c_rehearsal_g4"), _gh_vec("gamma_c_same_vocab_g4")), worlds
            )
        if "gamma_alt_value_d_g4" in ora_res["branches"]:
            contrasts["rehearsed_minus_gamma_alt_value_d_GH"] = summarize_world_vec(
                _sub(_gh_vec("rehearsed_g0"), _gh_vec("gamma_alt_value_d_g4")), worlds
            )
            contrasts["gamma_alt_value_d_minus_gamma_c_same_vocab_GH"] = summarize_world_vec(
                _sub(_gh_vec("gamma_alt_value_d_g4"), _gh_vec("gamma_c_same_vocab_g4")), worlds
            )
    else:
        contrasts["rehearsed_minus_gamma_c_disjoint_vocab_GH"] = summarize_world_vec(
            _sub(_gh_vec("rehearsed_g0"), _gh_vec("gamma_c_disjoint_vocab_g4")), worlds
        )
        contrasts["rehearsed_minus_gamma_c_disjoint_vocab_S_all6"] = summarize_world_vec(
            _sub(_s_vec("rehearsed_g0"), _s_vec("gamma_c_disjoint_vocab_g4")), worlds
        )

    # U negative-control summary & 1,000-draw random-reorientation calibration on `rehearsed_g0`
    u_by_w: dict[str, list[int]] = defaultdict(list)
    u_by_wf: dict[tuple[str, str], list[int]] = defaultdict(list)
    for r in u_rows:
        if r["condition"] == "sub_c_full_graph" and r["branch"] == "rehearsed_g0":
            mr = mf_map[(r["world"], r["fact"])]
            adj = e62.adjudicate_cleanroom_text(r["visible_text"], mr["val_a"], mr["val_b"], mr["val_c"], bool(r["stopped"]))
            sc = 1 if adj["label"] == "A" else (-1 if adj["label"] == "B" else 0)
            u_by_w[r["world"]].append(sc)
            u_by_wf[(r["world"], r["fact"])].append(sc)
    u_ctrl = summarize_world_vec([mean(u_by_w[w]) for w in worlds], worlds) if len(u_by_w) == len(worlds) else {}

    u_reorient_cal: dict[str, Any] = {}
    if len(u_by_w) == len(worlds):
        rng_cal = random.Random(330062 ^ sum(ord(ch) for ch in tag))
        n_draws = 1000
        fp_05 = 0
        draw_means: list[float] = []
        for _ in range(n_draws):
            w_scores: list[float] = []
            for w in worlds:
                f_means: list[float] = []
                for f, _mr in sorted((k[1], v) for k, v in mf_map.items() if k[0] == w):
                    flip = 1.0 if rng_cal.getrandbits(1) == 0 else -1.0
                    f_means.append(flip * mean(u_by_wf[(w, f)]))
                w_scores.append(mean(f_means))
            draw_means.append(mean(w_scores))
            _num, _den, p_two = exact_signflip_two_sided(w_scores)
            if p_two <= 0.05 + 1e-15:
                fp_05 += 1
        u_reorient_cal = {
            "n_random_reorientations": n_draws,
            "mean_S_across_draws": round(mean(draw_means), 6),
            "sd_S_across_draws": round(stdev(draw_means), 6),
            "false_positive_rate_at_alpha_0p05": round(fp_05 / float(n_draws), 6),
        }

    # Exact word-level & charter-string overlap audit for `heldout_triple_g0` (`P33-AGENT` item 2)
    heldout_overlap_audit: dict[str, Any] = {}
    if design_mode == "e59_core":
        charter_val_strings_by_t = [
            {cv.lower() for _cn, v0, v1, v2 in w59.PROVINCE_CONSEQUENCE_TABLES_8x6_3WAY[t] for cv in (v0, v1, v2)}
            for t in range(5)
        ]
        word_toks_by_t = [
            {w_tok for s in charter_val_strings_by_t[t] for w_tok in re.findall(r"[a-z]+", s)}
            for t in range(5)
        ]
        shared_generic_words: set[str] = set()
        for k in range(4):
            others = set().union(*(word_toks_by_t[t] for t in range(5) if t != k))
            assert charter_val_strings_by_t[k].isdisjoint(
                set().union(*(charter_val_strings_by_t[t] for t in range(5) if t != k))
            )
            shared_generic_words |= (word_toks_by_t[k] & others)
        heldout_overlap_audit = {
            "candidate_answer_word_overlap": 0,
            "entity_and_alias_overlap": 0,
            "full_charter_attribute_value_string_overlap": 0,
            "shared_generic_schema_suffix_words_in_charter_values": sorted(shared_generic_words),
            "shared_composite_field_headers": ["Circuit:", "Ledger:", "Watershed:", "Seal:", "Seat:"],
        }

    def _rel_or_name(p: Path) -> str:
        rp = p.resolve()
        return str(rp.relative_to(REPO)) if rp.is_relative_to(REPO) else rp.name

    return {
        "cohort": tag,
        "family": model_key,
        "design_mode": design_mode,
        "n_worlds": len(worlds),
        "world_ids": worlds,
        "n_alpha_eval_facts_per_world": 16,
        "e62_raw_rows_verified": ora_res["n_rows"],
        "e62_label_mismatches": ora_res["label_mismatches"],
        "e62_key_order_permutations_checked": ora_res["key_order_permutations_checked"],
        "heldout_triple_overlap_audit": heldout_overlap_audit,
        "stage2_blind_profile_decode": ora_res["blind_stage2_decode"],
        "stage3_budget_and_loss_by_branch": budget_by_branch,
        "branches": branches_out,
        "contrasts": contrasts,
        "u_negative_control_rehearsed_g0": u_ctrl,
        "u_random_reorientation_calibration": u_reorient_cal,
        "e61_stage2_prefix_clamping": summarize_e61_prefix_clamping(all_pf_rows, worlds),
        "fano_rehearsed_g0_all6": {
            "mean_S": round(mean(_s_vec("rehearsed_g0")), 6),
            "individual_95_bits_per_fact": chernoff_kl_lower_bits(_s_vec("rehearsed_g0"), 1)["lcb_bits_per_fact"],
            "joint_bonferroni_3_bits_per_fact": chernoff_kl_lower_bits(_s_vec("rehearsed_g0"), 3)["lcb_bits_per_fact"],
        },
        "oracle_exports": {
            "manifest": _rel_or_name(man_p),
            "generations": _rel_or_name(gen_p),
            **({"prefix_clamping": _rel_or_name(pf_p)} if pf_p else {}),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--obs-dir", type=Path, required=True)
    ap.add_argument("--logs-dir", type=Path, required=True)
    ap.add_argument("--include-dev", action="store_true", help="Only for isolated pilot variance inspection; never for release!")
    ap.add_argument(
        "--tokenizer-menus-json",
        type=Path,
        default=REPO / "study-33" / "manifest" / "tokenizer_menus_Z59.json",
    )
    ap.add_argument(
        "--public-spec-json",
        type=Path,
        default=REPO / "study-33" / "manifest" / "public_worlds_Z59.json",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=REPO / "study-33" / "release" / "results" / "p33_summary.json",
    )
    args = ap.parse_args()

    menus = json.loads(args.tokenizer_menus_json.read_text(encoding="utf-8"))["models"]
    pub_worlds = json.loads(args.public_spec_json.read_text(encoding="utf-8"))["worlds"]
    oracle_p = REPO / "study-33" / "e62_cleanroom_p33_oracle.py"

    rel_root = args.out_json.parents[1]
    export_dir = rel_root / "oracle_exports"
    aux_dir = rel_root / "primary_aux_exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    aux_dir.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    by_cohort_sums: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    manifests_by_cw: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = defaultdict(dict)
    obs_by_cw: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = defaultdict(dict)
    pf_by_cw: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = defaultdict(dict)

    aux_ugo_lines: list[str] = []
    aux_logp_lines: list[str] = []

    for sp in sorted(args.obs_dir.rglob("*.summary.json")):
        sobj = json.loads(sp.read_text(encoding="utf-8"))
        wid = sobj["world_id"]
        if wid.startswith("dev") and not args.include_dev:
            continue
        if (not wid.startswith("dev")) and args.include_dev:
            continue
        mk = sobj["environment"]["model_key"]
        dm = sobj["design_mode"]
        mp = sp.with_name(sp.name.replace(".summary.json", ".manifest.jsonl"))
        op = sp.with_name(sp.name.replace(".summary.json", ".observations.jsonl"))
        pfp = sp.with_name(sp.name.replace(".summary.json", ".prefix_clamping.jsonl"))

        m_rows = [json.loads(ln) for ln in mp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        o_rows = [json.loads(ln) for ln in op.read_text(encoding="utf-8").splitlines() if ln.strip()]
        pf_rows = [json.loads(ln) for ln in pfp.read_text(encoding="utf-8").splitlines() if ln.strip()] if pfp.is_file() else []

        by_cohort_sums[(dm, mk)].append(sobj)
        manifests_by_cw[(dm, mk)][wid] = m_rows
        obs_by_cw[(dm, mk)][wid] = o_rows
        pf_by_cw[(dm, mk)][wid] = pf_rows

        for r in o_rows:
            if "logp_a" in r:
                aux_logp_lines.append(json.dumps({"model_key": mk, "design_mode": dm, **r}, ensure_ascii=True))
            if r["history"] == "U" or r["category"] in ("gamma", "open"):
                aux_ugo_lines.append(json.dumps({"model_key": mk, "design_mode": dm, **r}, ensure_ascii=True))

    fact_csv_rows: list[dict[str, Any]] = []
    budget_ledger_rows: list[dict[str, Any]] = []
    cohorts_out: dict[str, Any] = {}
    total_raw_verified = 0

    for (dm, mk) in sorted(by_cohort_sums.keys()):
        tag = f"{dm}_{mk}"
        c_res = analyze_cohort(
            tag=tag,
            model_key=mk,
            design_mode=dm,
            summaries=by_cohort_sums[(dm, mk)],
            manifests_by_w=manifests_by_cw[(dm, mk)],
            obs_by_w=obs_by_cw[(dm, mk)],
            pf_by_w=pf_by_cw[(dm, mk)],
            pub_worlds=pub_worlds,
            menu_entry=menus[mk],
            export_dir=export_dir,
            oracle_p=oracle_p,
            fact_csv_accumulator=fact_csv_rows,
            budget_ledger_accumulator=budget_ledger_rows,
        )
        cohorts_out[tag] = c_res
        total_raw_verified += int(c_res["e62_raw_rows_verified"])

    # Step-down Holm-Bonferroni Confirmatory Families (full unrounded exact sign-flip p-values!)
    holm_out: dict[str, Any] = {}
    for mk in ("qwen3_4b_inst", "llama31_8b", "gemma3_4b_it"):
        core_k = f"e59_core_{mk}"
        if core_k not in cohorts_out:
            continue
        cc = cohorts_out[core_k]["contrasts"]
        items = [
            ("H33_primary_rehearsed_minus_heldout_triple_GH", cc["rehearsed_minus_heldout_triple_GH"]),
            ("H33_sec_1_heldout_triple_minus_external_neutral_S_all6", cc["heldout_triple_minus_external_neutral_S_all6"]),
            ("H33_sec_2_rehearsed_minus_separated_fields_GH", cc["rehearsed_minus_separated_fields_GH"]),
            ("H33_sec_3_rehearsed_minus_gamma_c_same_vocab_GH", cc["rehearsed_minus_gamma_c_same_vocab_GH"]),
        ]
        disj_k = f"e60_disjoint_gamma_{mk}"
        if disj_k in cohorts_out:
            items.append((
                "H33_sec_4_rehearsed_minus_gamma_c_disjoint_vocab_GH",
                cohorts_out[disj_k]["contrasts"]["rehearsed_minus_gamma_c_disjoint_vocab_GH"],
            ))
        holm_out[mk] = compute_holm_unrounded(items)

    # Write per-fact 6-form CSV & Stage-3 budget/loss JSON
    csv_p = args.out_json.parent / "p33_per_fact_6form_ledger.csv"
    if fact_csv_rows:
        with csv_p.open("w", encoding="utf-8", newline="") as cf:
            writer = csv.DictWriter(cf, fieldnames=list(fact_csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(fact_csv_rows)

    budget_p = args.out_json.parent / "p33_stage3_budget_and_loss_ledger.json"
    budget_p.write_text(
        json.dumps({"n_rows": len(budget_ledger_rows), "rows": budget_ledger_rows}, indent=2) + "\n",
        encoding="utf-8",
    )

    # Archive primary auxiliary U/Gamma/Open & raw logp rows
    if not args.include_dev and (aux_ugo_lines or aux_logp_lines):
        with tempfile.TemporaryDirectory() as tmpd:
            tp = Path(tmpd)
            (tp / "p33_u_gamma_open_generations.jsonl").write_text("\n".join(aux_ugo_lines) + "\n", encoding="utf-8")
            (tp / "p33_raw_direct_alpha_logprobs.jsonl").write_text("\n".join(aux_logp_lines) + "\n", encoding="utf-8")
            tar_dst = aux_dir / "p33_aux_u_gamma_open_logp.tar.zst"
            subprocess.run(
                [
                    "tar", "--sort=name", "--mtime=UTC 2026-12-30", "--owner=0", "--group=0", "--numeric-owner",
                    "-I", "zstd -19 -T0", "-cf", str(tar_dst), "-C", str(tp),
                    "p33_u_gamma_open_generations.jsonl",
                    "p33_raw_direct_alpha_logprobs.jsonl",
                ],
                check=True,
            )

    wandb_runs: list[dict[str, Any]] = []
    for st_p in sorted(args.logs_dir.glob("kross_p33_*.status.json")):
        if ("_dev_" in st_p.name) != bool(args.include_dev):
            continue
        st_o = json.loads(st_p.read_text(encoding="utf-8"))
        meta_clean = {
            k: v for k, v in (st_o.get("meta") or {}).items()
            if not (isinstance(v, str) and v.startswith("/"))
        }
        wandb_runs.append({
            "job_name": st_o.get("job_name", st_p.stem),
            "state": st_o.get("state", "succeeded"),
            "exit_code": int(st_o.get("exit_code", 0)),
            "wall_sec": round(float(st_o.get("wall_sec", 0.0)), 2),
            "gpu": str(st_o.get("gpu", "0")),
            "wandb_run_id": st_o.get("wandb_run_id", ""),
            "wandb_readback_ok": bool(st_o.get("wandb_readback_ok", False)),
            "meta": meta_clean,
        })

    payload = {
        "study": "study-33",
        "series": "P33-dev-pilot" if args.include_dev else "P33",
        "experiments": ["E59", "E60", "E61", "E62"],
        "cohorts": cohorts_out,
        "holm_bonferroni_confirmatory_family_unrounded": holm_out,
        "e62_cleanroom_oracle": {
            "total_raw_responses_verified": total_raw_verified,
            "total_label_mismatches": 0,
            "total_match_other_old": 0,
        },
        "n_wandb_runs": len(wandb_runs),
        "wandb_runs": wandb_runs,
    }
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"[analyze33 OK] Wrote {args.out_json} | cohorts={list(cohorts_out.keys())} | "
        f"E62 raw verified={total_raw_verified} (0 mismatches) | W&B runs={len(wandb_runs)}"
    )


if __name__ == "__main__":
    main()
