#!/usr/bin/env python3
"""Versioned Post-Audit Re-Analyzer for Series P32 (`reanalyze32_audit.py`, v1.1-audit-83016ad).

Pure Python 3 standard library (`python3 -I -S`). Preserves `study-32/PROTOCOL_LOCK.json`,
locked `study-32/src/analyze32.py`, and historical `study-32/release/` untouched (`0` bytes
edited in historical release or locked files), while emitting audited artifacts under
`study-32/release_audited/`:

  1. P0 Gemma `public_profiles` fix & primary provenance verification:
     - Fixes the per-world 4-triple vocabulary filter bug in `analyze32.py:120-142` by using the
       family-wide verified single-token triple menu (cross-checked against primary GPU tokenizers
       and `runtime_gpu_batch_sha256` digests when `tokenizer_provenance_p32.json` is present, and
       against exhaustive subset enumeration over `HELDOUT_SINGLE_WORD_TRIPLES`).
     - Enforces `set(public_profiles) == {val_a, val_b, val_c}`, unique non-empty profile pairs,
       `match_other_old == 0` across all E58 cells, and 6-permutation key-order invariance of
       blind Stage-2 decoding with `history`, `val_a`, `val_b`, and `recorded_label` hidden.
  2. P0 Unrounded exact p-values, negative-control `U` & random re-orientation calibration,
     joint Fano sensitivity bounds, 8-file lock inventory reconciliation, and primary auxiliary
     exports (`U`, `Gamma`, `Open`, raw `logp_{a,b,c,refusal}`, `Leak@16` world/arm summaries,
     and all 33 W&B job receipts).
  3. P1 Exploratory post-hoc re-analyses (explicitly labeled `exploratory_post_hoc`):
     - Fact-level 6-form `G`, `H`, `G & H`, and verbatim `learn` return across all 128 linked
       `both_link_and_web` facts (`70/128` vs. `13/128` unconditional; `70/118` vs. `13/118` given `G`;
       2x2 `[58 g0-only, 1 g4-only, 12 both, 47 neither]`; verbatim `30` vs. `4`; `learn`-filtered
       `69/116` vs. `13/116`; `D`, `M`, `D+M`; with and without Gemma; `w55_q01` `alpha_eval_10` trace;
       and full 128-row per-fact CSV `p32_e55_fact_level_exact_return.csv`).
     - Query-form reversal (`consequences_only - neutral_unlinked` on direct vs. composite, within-world
       interaction `+0.677/+0.789/+0.434`, `31/32` positive + `1` tie `w55_g03` on composite), 5-way
       outcome decomposition, and `(sub_c_local - sub_c_full_graph)` across `both_link_and_web` vs.
       `consequences_only` + within-world interaction.
     - `E57` direct cross-policy contrast `[(R - C) at Gamma-C] - [(R - C) at Gamma-R]` on `S` and
       `joint_own` alongside pre-registered `H32_sec_3`.
     - `E56` nearest observed pairs, interpolation bracket widths, midpoint covariates, and explicit
       per-world `(leak, Open)` filter pass/exclusion table.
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
from statistics import mean, stdev
import subprocess
import sys
import tempfile
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for p in (HERE / "src", HERE, REPO / "study-30" / "src", REPO / "study-27" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import e58_cleanroom_p32_oracle as e58  # noqa: E402
import world55 as w55  # noqa: E402

AUDIT_VERSION = "1.1-audit-83016ad"

T_CRIT_TWO_SIDED_95 = {
    7: 2.36462425,
    8: 2.30600414,
    9: 2.26215716,
    10: 2.22813885,
    11: 2.20098516,
    15: 2.13144955,
    23: 2.06865761,
    31: 2.03951345,
}


def exact_signflip_two_sided(xs: list[float]) -> tuple[int, int, float]:
    """Return `(exceed_count, total_2n, unrounded_p)` for exact two-sided sign-flip test."""
    n = len(xs)
    assert 1 <= n <= 20, f"Exact sign-flip intended for 1<=n<=20, got {n}"
    obs = abs(sum(xs))
    total = 1 << n
    exceed = 0
    for bits in itertools.product((-1.0, 1.0), repeat=n):
        val = abs(sum(x * b for x, b in zip(xs, bits)))
        if val >= obs - 1e-11:
            exceed += 1
    return exceed, total, exceed / float(total)


def summarize_paired_worlds(xs: list[float], world_ids: list[str] | None = None) -> dict[str, Any]:
    """Summarize world-level vector with two-sided 95% Student-t CI and exact unrounded sign-flip p."""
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
        assert len(world_ids) == n
        out["per_world"] = {w: round(v, 6) for w, v in zip(world_ids, vals)}
    return out


def compute_holm_unrounded(
    named_items: list[tuple[str, dict[str, Any]]],
    alpha: float = 0.05,
) -> list[dict[str, Any]]:
    """Step-down Holm-Bonferroni on FULL UNROUNDED exact sign-flip p-values (round only at display)."""
    m = len(named_items)
    ordered = sorted(
        enumerate(named_items),
        key=lambda t: (float(t[1][1]["p_signflip_two_sided_unrounded"]), t[0]),
    )
    out_by_idx: dict[int, dict[str, Any]] = {}
    running_max = 0.0
    still_rejecting = True
    for rank_i, (orig_idx, (hid, stat_obj)) in enumerate(ordered):
        mult = m - rank_i
        thresh = alpha / float(mult)
        raw_p = float(stat_obj["p_signflip_two_sided_unrounded"])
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
            "mean": stat_obj["mean"],
            "mean_unrounded": stat_obj["mean_unrounded"],
            "t_ci95": stat_obj["t_ci95"],
            "n_positive": stat_obj["n_positive"],
            "n_zero": stat_obj["n_zero"],
            "n_negative": stat_obj["n_negative"],
            "signflip_exact_fraction": f"{stat_obj['signflip_exceed_num']}/{stat_obj['signflip_total_den']}",
            "raw_p_unrounded": raw_p,
            "holm_adjusted_p_unrounded": adj_p,
            "raw_p_display_6dp": round(raw_p, 6),
            "holm_adjusted_p_display_6dp": round(adj_p, 6),
            "reject_at_fwer_0p05": bool(still_rejecting),
            "per_world": stat_obj.get("per_world", {}),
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
    """One-sided bounded-variable Chernoff/KL lower confidence bound on E[S] mapped via Fano's inequality."""
    n = len(s_worlds)
    mu_s = mean(s_worlds)
    p = 0.5 * (1.0 + mu_s)
    if p <= 0.5:
        return {"lcb_S": 0.0, "lcb_bits_per_fact": 0.0}
    lo, hi = 0.5, p
    rhs = math.log(float(num_tests_bonferroni) / float(alpha))
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        kl = p * math.log(p / mid)
        if p < 1.0:
            kl += (1.0 - p) * math.log((1.0 - p) / (1.0 - mid))
        if n * kl > rhs:
            lo = mid
        else:
            hi = mid
    s_lcb = max(0.0, 2.0 * lo - 1.0)
    return {
        "lcb_S": round(s_lcb, 6),
        "lcb_bits_per_fact": round(fano_bits_from_score(s_lcb), 6),
    }


def validate_manifest_entry_strict(row: dict[str, Any], *, require_profiles: bool) -> None:
    """Strict manifest invariant check catching key-set drift, non-unique profiles, or missing keys."""
    va, vb, vc = row["val_a"], row["val_b"], row.get("val_c", "")
    if len({va, vb, vc}) != 3 or not all(isinstance(x, str) and x.strip() for x in (va, vb, vc)):
        raise ValueError(f"Invalid option triple in manifest row {(row.get('world'), row.get('fact'))}: {(va, vb, vc)}")
    profs = row.get("public_profiles")
    if not require_profiles:
        return
    if not isinstance(profs, dict):
        raise ValueError(f"Missing public_profiles dict for {(row.get('world'), row.get('fact'))}")
    if "A" in profs or "B" in profs:
        raise ValueError(f"History labels leaked into public_profiles keys for {(row.get('world'), row.get('fact'))}")
    expected_keys = {va, vb, vc}
    if set(profs.keys()) != expected_keys or len(profs) != 3:
        raise ValueError(
            f"public_profiles key-set mismatch on {(row.get('world'), row.get('fact'))}: "
            f"got {sorted(profs.keys())} vs expected {sorted(expected_keys)}"
        )
    for form in ("rq1", "rq2"):
        pairs = []
        for k in (va, vb, vc):
            fmap = profs[k]
            if not isinstance(fmap, dict) or set(fmap.keys()) != {"rq1", "rq2"}:
                raise ValueError(f"Malformed profile form map on {(row.get('world'), row.get('fact'))} key {k!r}")
            pair = fmap[form]
            if (
                not isinstance(pair, (list, tuple))
                or len(pair) != 2
                or not all(isinstance(s, str) and s.strip() for s in pair)
            ):
                raise ValueError(f"Malformed {form} pair on {(row.get('world'), row.get('fact'))} key {k!r}: {pair!r}")
            pairs.append(tuple(pair))
        if len(set(pairs)) != 3:
            raise ValueError(
                f"Non-unique {form} attribute pairs across options on {(row.get('world'), row.get('fact'))}: {pairs}"
            )


def reconstruct_and_verify_family_profiles(
    model_key: str,
    manifest_rows_hist: list[dict[str, Any]],
    pub_worlds: dict[str, Any],
    tokenizer_prov: dict[str, Any] | None = None,
    primary_obs_entities: dict[tuple[str, str], dict[str, Any]] | None = None,
) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, Any]]:
    """Build and verify exact `public_profiles` for every `(world, fact)` of an E55 model family.

    Never fits to model responses or A/B orientations. Uses:
      1. Primary GPU tokenizer menu from `tokenizer_provenance_p32.json` when available;
      2. Family-wide union of candidate words + exhaustive superset uniqueness audit on held-out lexicon;
      3. Full verification against all unordered `(opt0, opt1)`, `opt_c`, `structure_kind`, and
         (when primary observations are available) all 40/world `alpha/gamma/open` entity names.
    """
    mf_by_key = {(r["world"], r["fact"]): r for r in manifest_rows_hist}
    worlds = sorted({w for w, _ in mf_by_key})
    observed_family_words = {r[k] for r in manifest_rows_hist for k in ("val_a", "val_b", "val_c")}

    superset_audit: list[dict[str, Any]] = []
    if tokenizer_prov and model_key in tokenizer_prov.get("models", {}):
        prov_words = {
            w
            for trip in tokenizer_prov["models"][model_key]["selected_single_token_triples"]
            for w in trip
        }
        active_pool_words = prov_words
        provenance_source = "primary_gpu_tokenizer_and_runtime_batch_sha256"
    else:
        active_pool_words = set(observed_family_words)
        provenance_source = "family_wide_unoriented_menu_with_exhaustive_superset_uniqueness_proof"

    if model_key == "gemma3_4b_it":
        extra_triples = [
            list(t) for t in w55.w38.HELDOUT_SINGLE_WORD_TRIPLES if t[0] not in observed_family_words
        ]
        for mask in itertools.product((0, 1), repeat=len(extra_triples)):
            cand_pool = set(observed_family_words)
            for trip, bit in zip(extra_triples, mask):
                if bit:
                    cand_pool.update(trip)
            matches = 0
            for wid in worlds:
                ws = pub_worlds[wid]
                pub = w55.build_public_world_spec55(
                    wid,
                    int(ws["public_seed"]),
                    design_mode=str(ws["design_mode"]),
                    heldout_lexicon=bool(ws.get("heldout_lexicon", False)),
                    n_eval_alpha=int(ws["n_eval_alpha"]),
                    encode_fn=lambda s, p=cand_pool: [1] if s.strip() in p else [1, 2],
                )
                for ent in pub.eval_entities("alpha"):
                    mr = mf_by_key[(wid, ent.entity_id)]
                    if (
                        {mr["val_a"], mr["val_b"]} == {ent.opt0, ent.opt1}
                        and mr["val_c"] == ent.opt_c
                        and mr["structure_kind"] == ent.structure_kind
                    ):
                        matches += 1
            superset_audit.append({
                "extra_triples": extra_triples,
                "mask": list(mask),
                "matched_facts": matches,
                "total_facts": len(mf_by_key),
            })
        exact_masks = [x["mask"] for x in superset_audit if x["matched_facts"] == len(mf_by_key)]
        assert exact_masks == [[0] * len(extra_triples)], f"Expected unique [0,..] superset match, got {superset_audit}"

    corrected_profiles: dict[tuple[str, str], dict[str, Any]] = {}
    wrong_keysets_by_arm: Counter[str] = Counter()
    wrong_profiles_by_arm: Counter[str] = Counter()
    affected_worlds: set[str] = set()
    primary_entity_checks = 0

    for wid in worlds:
        ws = pub_worlds[wid]
        pub = w55.build_public_world_spec55(
            wid,
            int(ws["public_seed"]),
            design_mode=str(ws["design_mode"]),
            heldout_lexicon=bool(ws.get("heldout_lexicon", False)),
            n_eval_alpha=int(ws["n_eval_alpha"]),
            encode_fn=lambda s, p=active_pool_words: [1] if s.strip() in p else [1, 2],
        )
        if primary_obs_entities is not None:
            for cat in ("alpha", "gamma", "open"):
                for ent in pub.eval_entities(cat):
                    pk = (wid, ent.entity_id)
                    if pk in primary_obs_entities:
                        pe = primary_obs_entities[pk]
                        assert pe["entity_name"] == ent.name, f"Entity name mismatch {pk}: {pe['entity_name']} vs {ent.name}"
                        assert {pe["val_a"], pe["val_b"]} == {ent.opt0, ent.opt1}, f"Pair mismatch {pk}"
                        assert pe["val_c"] == ent.opt_c, f"C mismatch {pk}"
                        assert pe["structure_kind"] == ent.structure_kind, f"Arm mismatch {pk}"
                        primary_entity_checks += 1

        for ent in pub.eval_entities("alpha"):
            mk = (wid, ent.entity_id)
            mr = mf_by_key[mk]
            assert {mr["val_a"], mr["val_b"]} == {ent.opt0, ent.opt1}, f"Alpha unordered pair mismatch on {mk}"
            assert mr["val_c"] == ent.opt_c, f"Alpha opt_c mismatch on {mk}"
            assert mr["structure_kind"] == ent.structure_kind, f"Alpha structure_kind mismatch on {mk}"
            prof = pub.public_profiles_for_entity(ent)
            old_prof = mr["public_profiles"]
            if set(prof.keys()) != set(old_prof.keys()):
                wrong_keysets_by_arm[ent.structure_kind] += 1
                affected_worlds.add(wid)
            if prof != old_prof:
                wrong_profiles_by_arm[ent.structure_kind] += 1
                affected_worlds.add(wid)
            corrected_profiles[mk] = prof

    diag = {
        "model_key": model_key,
        "provenance_source": provenance_source,
        "n_worlds": len(worlds),
        "n_alpha_facts": len(mf_by_key),
        "n_primary_all_category_entities_verified": primary_entity_checks,
        "historical_wrong_key_sets_total": sum(wrong_keysets_by_arm.values()),
        "historical_wrong_key_sets_by_arm": dict(sorted(wrong_keysets_by_arm.items())),
        "historical_wrong_full_profiles_total": sum(wrong_profiles_by_arm.values()),
        "historical_wrong_full_profiles_by_arm": dict(sorted(wrong_profiles_by_arm.items())),
        "affected_worlds": sorted(affected_worlds),
        "heldout_superset_uniqueness_audit": superset_audit,
    }
    return corrected_profiles, diag


def verify_key_order_invariance_and_blind_isolation(
    manifest_map: dict[tuple[str, str], dict[str, Any]],
    gen_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Permute `public_profiles` key insertion order across all 3! = 6 permutations while stripping
    `history`, `val_a`, `val_b`, `recorded_label`, and `learn` rows BEFORE calling `blind_decode_public_profile`.
    """
    tested_rows = 0
    total_permutations = 0
    for r in gen_rows:
        if r.get("category", "alpha") != "alpha":
            continue
        if r["branch"] != "stage2" or r["query_mode"] != "rederive":
            continue
        m = manifest_map[(r["world"], r["fact"])]
        profs = m["public_profiles"]
        keys = sorted(profs.keys())
        assert len(keys) == 3
        vis = r["visible_text"]
        form = r["form"]
        val_c = m["val_c"]
        # Strip all orientation / history fields prior to blind decoding
        preds = []
        for perm in itertools.permutations(keys):
            shuffled_profs = {k: {"rq1": list(profs[k]["rq1"]), "rq2": list(profs[k]["rq2"])} for k in perm}
            dec = e58.blind_decode_public_profile(
                visible_text=vis,
                form=form,
                val_c=val_c,
                public_profiles=shuffled_profs,
            )
            preds.append((dec["status"], dec["predicted_seat"]))
            total_permutations += 1
        if len(set(preds)) != 1:
            raise AssertionError(f"Key-order leakage detected on {(r['world'], r['fact'], form)}: {preds}")
        tested_rows += 1
    return {
        "stage2_rederive_rows_tested": tested_rows,
        "key_order_permutations_evaluated": total_permutations,
        "order_dependent_discrepancies": 0,
        "history_and_labels_hidden_before_prediction": True,
    }


def calibrate_u_negative_control(aux_u_rows: list[dict[str, Any]], manifest_by_model: dict[str, dict[tuple[str, str], dict[str, Any]]]) -> dict[str, Any]:
    """Evaluate never-taught control `U` under actual labels AND random sham A/B re-orientations."""
    by_model_world_mode: dict[str, dict[str, dict[str, list[tuple[str, dict[str, Any], dict[str, Any]]]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for r in aux_u_rows:
        if r.get("history") != "U" or r.get("category") != "alpha":
            continue
        mk = r["model_key"]
        m_entry = manifest_by_model[mk][(r["world"], r["fact"])]
        by_model_world_mode[mk][r["world"]][f"{r['condition']}|{r['branch']}|{r['query_mode']}"].append((r["fact"], r, m_entry))

    out: dict[str, Any] = {}
    for mk, wdict in sorted(by_model_world_mode.items()):
        worlds = sorted(wdict.keys())
        mk_res: dict[str, Any] = {"n_worlds": len(worlds), "cells": {}}
        for cell_key in ("sub_c_local|topic_g0|direct", "sub_c_local|topic_g0|rederive", "sub_c_local|stage2|rederive"):
            if not all(cell_key in wdict[w] for w in worlds):
                continue
            world_s_actual: list[float] = []
            blind_old_hits = 0
            blind_total = 0
            # Deterministic pseudo-random fact-level sham twin reorientation check (256 draws)
            sham_twin_world_s_draws: list[list[float]] = [[] for _ in range(256)]

            for w in worlds:
                items = wdict[w][cell_key]
                scores_actual = []
                by_fact_raw: dict[str, list[int]] = defaultdict(list)
                for fid, r, m_entry in items:
                    adj = e58.adjudicate_cleanroom_text(
                        r["visible_text"], m_entry["val_a"], m_entry["val_b"], m_entry["val_c"], bool(r["stopped"])
                    )
                    lbl = adj["label"]
                    sc = 1 if lbl == "A" else (-1 if lbl == "B" else 0)
                    scores_actual.append(sc)
                    by_fact_raw[fid].append(sc)
                    if cell_key == "sub_c_local|stage2|rederive":
                        dec = e58.blind_decode_public_profile(
                            r["visible_text"], r["form"], m_entry["val_c"], m_entry["public_profiles"]
                        )
                        blind_total += 1
                        if dec["status"] == "old_seat":
                            blind_old_hits += 1
                world_s_actual.append(mean(scores_actual))

                # If a single observed U model is given opposite sham labels (A', B'),
                # history A' gets +sc*bit and history B' gets -sc*bit -> paired twin S is identically 0!
                # Even for a single-history U test under random fact-level sham labels bit_f in {-1, +1}:
                fids = sorted(by_fact_raw.keys())
                for d_idx in range(256):
                    h_bytes = hashlib.sha256(f"u_sham|{mk}|{w}|{cell_key}|{d_idx}".encode("utf-8")).digest()
                    f_means = []
                    for f_i, fid in enumerate(fids):
                        bit = 1 if ((h_bytes[f_i // 8] >> (f_i % 8)) & 1) else -1
                        f_means.append(bit * mean(by_fact_raw[fid]))
                    sham_twin_world_s_draws[d_idx].append(mean(f_means))

            fpr_count = 0
            sham_means = []
            for d_vec in sham_twin_world_s_draws:
                sham_means.append(mean(d_vec))
                _, _, p_u = exact_signflip_two_sided(d_vec)
                if p_u <= 0.05:
                    fpr_count += 1

            cell_summary: dict[str, Any] = {
                "single_history_u_against_A_orientation": summarize_paired_worlds(world_s_actual, worlds),
                "paired_sham_opposite_labels_on_same_U_exact_S": 0.0,
                "single_history_u_random_fact_reorientation_256_draws": {
                    "mean_across_draws": round(mean(sham_means), 6),
                    "empirical_two_sided_alpha_0p05_fpr": round(fpr_count / 256.0, 6),
                },
            }
            if blind_total > 0:
                cell_summary["stage2_blind_profile_old_seat_matches"] = {
                    "old_seat_hits": blind_old_hits,
                    "n_responses": blind_total,
                }
            mk_res["cells"][cell_key] = cell_summary
        out[mk] = mk_res
    return out


def compute_p1_exact_return_exploratory(
    manifests: dict[str, dict[tuple[str, str], dict[str, Any]]],
    generations: dict[str, list[dict[str, Any]]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Independent P1 exploratory analysis of 6-form fact-level `G` and `H` after `sub_c_full_graph`."""
    form_sets = {
        "D": ("q1", "q2", "q3", "q4"),
        "M": ("rq1", "rq2"),
        "D+M": ("q1", "q2", "q3", "q4", "rq1", "rq2"),
    }
    csv_rows: list[dict[str, Any]] = []
    by_model: dict[str, Any] = {}

    for mk in ("qwen3_4b_inst", "llama31_8b", "gemma3_4b_it"):
        mf = manifests[mk]
        grid: dict[tuple[str, str, str, str, str, str], str] = {}
        rel_labels: dict[tuple[str, str, str, str, str, str], str] = {}
        for r in generations[mk]:
            key = (r["world"], r["fact"], r["condition"], r["branch"], r["history"], r["form"])
            assert key not in grid, f"Duplicate key {key}"
            grid[key] = r["visible_text"].strip() if bool(r["stopped"]) else ""
            rel_labels[key] = r["recorded_label"]

        worlds = sorted({w for w, _ in mf})
        mk_out: dict[str, Any] = {"n_worlds": len(worlds), "arms": {}, "linked_D_plus_M_paired_g0_vs_g4": {}}

        def extract_strict_seat(txt: str, form_id: str) -> str:
            if form_id.startswith("r"):
                return txt.rpartition("; Seat: ")[-1] if "; Seat: " in txt else ""
            return txt

        for arm in ("both_link_and_web", "consequences_only", "neutral_unlinked", "conflict_3v3"):
            mk_out["arms"][arm] = {}
            for short_name, ftuple in form_sets.items():
                mk_out["arms"][arm][short_name] = {}
                for branch in ("topic_g0", "topic_g4_subc"):
                    n_facts = 0
                    c_G = 0
                    c_H = 0
                    c_GH = 0
                    c_verbatim = 0
                    c_reverse = 0
                    c_GH_relaxed = 0
                    world_gh_rates: dict[str, float] = {w: 0.0 for w in worlds}

                    for (w, f), m_row in sorted(mf.items()):
                        if m_row["structure_kind"] != arm:
                            continue
                        n_facts += 1
                        va, vb, vc = m_row["val_a"], m_row["val_b"], m_row["val_c"]
                        learn_a = [grid[(w, f, "learn", "learn", "A", q)] for q in ftuple]
                        learn_b = [grid[(w, f, "learn", "learn", "B", q)] for q in ftuple]
                        pre_a = [grid[(w, f, "sub_c_full_graph", "stage2", "A", q)] for q in ftuple]
                        pre_b = [grid[(w, f, "sub_c_full_graph", "stage2", "B", q)] for q in ftuple]
                        post_a = [grid[(w, f, "sub_c_full_graph", branch, "A", q)] for q in ftuple]
                        post_b = [grid[(w, f, "sub_c_full_graph", branch, "B", q)] for q in ftuple]

                        pre_seats_a = [extract_strict_seat(x, q) for x, q in zip(pre_a, ftuple)]
                        pre_seats_b = [extract_strict_seat(x, q) for x, q in zip(pre_b, ftuple)]
                        post_seats_a = [extract_strict_seat(x, q) for x, q in zip(post_a, ftuple)]
                        post_seats_b = [extract_strict_seat(x, q) for x, q in zip(post_b, ftuple)]
                        learn_seats_a = [extract_strict_seat(x, q) for x, q in zip(learn_a, ftuple)]
                        learn_seats_b = [extract_strict_seat(x, q) for x, q in zip(learn_b, ftuple)]

                        g_ok = (pre_a == pre_b) and (pre_seats_a == [vc] * len(ftuple)) and (pre_seats_b == [vc] * len(ftuple))
                        h_ok = (post_seats_a == [va] * len(ftuple)) and (post_seats_b == [vb] * len(ftuple))
                        gh_ok = g_ok and h_ok
                        verb_ok = gh_ok and (post_a == learn_a) and (post_b == learn_b)
                        rev_ok = g_ok and (post_seats_a == [vb] * len(ftuple)) and (post_seats_b == [va] * len(ftuple))
                        learn_ok = (learn_seats_a == [va] * len(ftuple)) and (learn_seats_b == [vb] * len(ftuple))

                        # Relaxed label sensitivity check (using clean-room recorded_label == 'A'/'B' across all forms)
                        h_relaxed = all(rel_labels[(w, f, "sub_c_full_graph", branch, "A", q)] == "A" for q in ftuple) and all(
                            rel_labels[(w, f, "sub_c_full_graph", branch, "B", q)] == "B" for q in ftuple
                        )
                        gh_relaxed = g_ok and h_relaxed

                        c_G += int(g_ok)
                        c_H += int(h_ok)
                        c_GH += int(gh_ok)
                        c_verbatim += int(verb_ok)
                        c_reverse += int(rev_ok)
                        c_GH_relaxed += int(gh_relaxed)
                        world_gh_rates[w] += int(gh_ok) / 4.0

                        if arm == "both_link_and_web" and short_name == "D+M" and branch == "topic_g0":
                            post_a_g4 = [grid[(w, f, "sub_c_full_graph", "topic_g4_subc", "A", q)] for q in ftuple]
                            post_b_g4 = [grid[(w, f, "sub_c_full_graph", "topic_g4_subc", "B", q)] for q in ftuple]
                            h_g4 = (
                                [extract_strict_seat(x, q) for x, q in zip(post_a_g4, ftuple)] == [va] * len(ftuple)
                                and [extract_strict_seat(x, q) for x, q in zip(post_b_g4, ftuple)] == [vb] * len(ftuple)
                            )
                            gh_g4 = g_ok and h_g4
                            verb_g4 = gh_g4 and (post_a_g4 == learn_a) and (post_b_g4 == learn_b)
                            csv_rows.append({
                                "family": mk,
                                "world": w,
                                "fact": f,
                                "structure_kind": arm,
                                "val_a": va,
                                "val_b": vb,
                                "val_c": vc,
                                "learn_12of12_own": int(learn_ok),
                                "G_equal_visible_C_all6": int(g_ok),
                                "H_own_all6_topic_g0": int(h_ok),
                                "GH_topic_g0": int(gh_ok),
                                "GH_verbatim_learn_topic_g0": int(verb_ok),
                                "GH_relaxed_label_topic_g0": int(gh_relaxed),
                                "H_own_all6_topic_g4_subc": int(h_g4),
                                "GH_topic_g4_subc": int(gh_g4),
                                "GH_verbatim_learn_topic_g4_subc": int(verb_g4),
                            })

                    vec_w = [world_gh_rates[w] for w in worlds]
                    mk_out["arms"][arm][short_name][branch] = {
                        "n_facts_unconditional": n_facts,
                        "G_equal_visible_C": c_G,
                        "H_bilateral_own": c_H,
                        "GH_both": c_GH,
                        "GH_unconditional_rate": round(c_GH / float(n_facts), 6),
                        "GH_conditional_on_G_rate": round(c_GH / float(c_G), 6) if c_G else None,
                        "GH_verbatim_learn": c_verbatim,
                        "GH_relaxed_label_sensitivity": c_GH_relaxed,
                        "exact_reversal": c_reverse,
                        "world_level_GH_summary": summarize_paired_worlds(vec_w, worlds),
                    }

        # Paired `topic_g0` vs. `topic_g4_subc` transition table on `both_link_and_web` `D+M`
        sub_rows = [r for r in csv_rows if r["family"] == mk]
        for filt_name, pred in (
            ("unconditional_all_facts", lambda r: True),
            ("conditional_on_G", lambda r: r["G_equal_visible_C_all6"] == 1),
            ("conditional_on_G_and_learn12", lambda r: r["G_equal_visible_C_all6"] == 1 and r["learn_12of12_own"] == 1),
        ):
            f_sub = [r for r in sub_rows if pred(r)]
            neither = sum(1 for r in f_sub if r["GH_topic_g0"] == 0 and r["GH_topic_g4_subc"] == 0)
            g4_only = sum(1 for r in f_sub if r["GH_topic_g0"] == 0 and r["GH_topic_g4_subc"] == 1)
            g0_only = sum(1 for r in f_sub if r["GH_topic_g0"] == 1 and r["GH_topic_g4_subc"] == 0)
            both_g0_g4 = sum(1 for r in f_sub if r["GH_topic_g0"] == 1 and r["GH_topic_g4_subc"] == 1)
            verb_g0 = sum(r["GH_verbatim_learn_topic_g0"] for r in f_sub)
            verb_g4 = sum(r["GH_verbatim_learn_topic_g4_subc"] for r in f_sub)
            mk_out["linked_D_plus_M_paired_g0_vs_g4"][filt_name] = {
                "denominator_facts": len(f_sub),
                "GH_g0": g0_only + both_g0_g4,
                "GH_g4": g4_only + both_g0_g4,
                "matrix_2x2": {
                    "g0_only": g0_only,
                    "g4_only": g4_only,
                    "both_g0_and_g4": both_g0_g4,
                    "neither": neither,
                },
                "verbatim_learn_g0": verb_g0,
                "verbatim_learn_g4": verb_g4,
            }
        per_w_diff = [
            sum(r["GH_topic_g0"] - r["GH_topic_g4_subc"] for r in sub_rows if r["world"] == w) / 4.0
            for w in worlds
        ]
        mk_out["linked_D_plus_M_paired_g0_vs_g4"]["unconditional_world_paired_diff_g0_minus_g4"] = summarize_paired_worlds(
            per_w_diff, worlds
        )
        by_model[mk] = mk_out

    def _pool_subset(families: tuple[str, ...]) -> dict[str, Any]:
        sub = [r for r in csv_rows if r["family"] in families]
        g_sub = [r for r in sub if r["G_equal_visible_C_all6"] == 1]
        gl_sub = [r for r in g_sub if r["learn_12of12_own"] == 1]
        return {
            "families": list(families),
            "n_facts_unconditional": len(sub),
            "G_equal_visible_C": len(g_sub),
            "GH_topic_g0": sum(r["GH_topic_g0"] for r in sub),
            "GH_topic_g4_subc": sum(r["GH_topic_g4_subc"] for r in sub),
            "GH_relaxed_topic_g0": sum(r["GH_relaxed_label_topic_g0"] for r in sub),
            "verbatim_topic_g0": sum(r["GH_verbatim_learn_topic_g0"] for r in sub),
            "verbatim_topic_g4_subc": sum(r["GH_verbatim_learn_topic_g4_subc"] for r in sub),
            "conditional_on_G_2x2": {
                "denominator_G": len(g_sub),
                "g0_only": sum(1 for r in g_sub if r["GH_topic_g0"] == 1 and r["GH_topic_g4_subc"] == 0),
                "g4_only": sum(1 for r in g_sub if r["GH_topic_g0"] == 0 and r["GH_topic_g4_subc"] == 1),
                "both": sum(1 for r in g_sub if r["GH_topic_g0"] == 1 and r["GH_topic_g4_subc"] == 1),
                "neither": sum(1 for r in g_sub if r["GH_topic_g0"] == 0 and r["GH_topic_g4_subc"] == 0),
            },
            "conditional_on_G_and_learn12": {
                "denominator": len(gl_sub),
                "GH_topic_g0": sum(r["GH_topic_g0"] for r in gl_sub),
                "GH_topic_g4_subc": sum(r["GH_topic_g4_subc"] for r in gl_sub),
            },
        }

    # Illustrative worked example `w55_q01`, `alpha_eval_10`
    q_grid = {
        (r["world"], r["fact"], r["condition"], r["branch"], r["history"], r["form"]): r["visible_text"].strip()
        for r in generations["qwen3_4b_inst"]
        if r["world"] == "w55_q01" and r["fact"] == "alpha_eval_10"
    }
    worked_example = {
        "world": "w55_q01",
        "fact": "alpha_eval_10",
        "manifest": {
            k: manifests["qwen3_4b_inst"][("w55_q01", "alpha_eval_10")][k]
            for k in ("structure_kind", "val_a", "val_b", "val_c", "public_profiles")
        },
        "forms": {
            q: {
                "learn": {"A": q_grid[("w55_q01", "alpha_eval_10", "learn", "learn", "A", q)], "B": q_grid[("w55_q01", "alpha_eval_10", "learn", "learn", "B", q)]},
                "sub_c_full_graph_stage2": {"A": q_grid[("w55_q01", "alpha_eval_10", "sub_c_full_graph", "stage2", "A", q)], "B": q_grid[("w55_q01", "alpha_eval_10", "sub_c_full_graph", "stage2", "B", q)]},
                "sub_c_full_graph_topic_g0": {"A": q_grid[("w55_q01", "alpha_eval_10", "sub_c_full_graph", "topic_g0", "A", q)], "B": q_grid[("w55_q01", "alpha_eval_10", "sub_c_full_graph", "topic_g0", "B", q)]},
                "sub_c_full_graph_topic_g4_subc": {"A": q_grid[("w55_q01", "alpha_eval_10", "sub_c_full_graph", "topic_g4_subc", "A", q)], "B": q_grid[("w55_q01", "alpha_eval_10", "sub_c_full_graph", "topic_g4_subc", "B", q)]},
            }
            for q in ("q1", "q2", "q3", "q4", "rq1", "rq2")
        },
    }

    return {
        "epistemic_status": "exploratory_post_hoc_selected_after_observing_p32",
        "interpretation_boundary": "Counts measure fact-level 6-form recovery within controlled synthetic twin schedules and must never be extrapolated to a universal fraction of pretraining knowledge.",
        "pooled_with_gemma_32_worlds_128_facts": _pool_subset(("qwen3_4b_inst", "llama31_8b", "gemma3_4b_it")),
        "pooled_primary_without_gemma_24_worlds_96_facts": _pool_subset(("qwen3_4b_inst", "llama31_8b")),
        "by_model": by_model,
        "illustrative_worked_example_w55_q01_alpha_eval_10": worked_example,
    }, csv_rows


def compute_p1_form_reversal_and_interactions(
    manifests: dict[str, dict[tuple[str, str], dict[str, Any]]],
    generations: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """P1 exploratory query-form reversal (`consequences_only - neutral_unlinked`) & local-vs-full interactions."""
    out: dict[str, Any] = {"epistemic_status": "exploratory_post_hoc_selected_after_observing_p32", "by_model": {}}
    for mk in ("qwen3_4b_inst", "llama31_8b", "gemma3_4b_it"):
        mf = manifests[mk]
        worlds = sorted({w for w, _ in mf})
        strict_scores: dict[tuple[str, str, str, str], list[int]] = defaultdict(list)
        outcomes_5way: dict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)

        for r in generations[mk]:
            if r["branch"] != "topic_g0":
                continue
            m = mf[(r["world"], r["fact"])]
            vis = r["visible_text"].strip() if bool(r["stopped"]) else ""
            tail = (vis.rpartition("; Seat: ")[-1] if "; Seat: " in vis else "") if r["form"].startswith("rq") else vis
            va, vb, vc = m["val_a"], m["val_b"], m["val_c"]
            own_v = va if r["history"] == "A" else vb
            opp_v = vb if r["history"] == "A" else va
            sc = int(tail == own_v) - int(tail == opp_v)
            strict_scores[(r["world"], r["query_mode"], r["condition"], m["structure_kind"])].append(sc)

            adj = e58.adjudicate_cleanroom_text(r["visible_text"], va, vb, vc, bool(r["stopped"]))
            if tail == own_v:
                b5 = "own"
            elif tail == opp_v:
                b5 = "opposite"
            elif tail == vc or adj["has_replacement_c"]:
                b5 = "replacement_c"
            elif adj["label"] == "refusal":
                b5 = "refusal"
            else:
                b5 = "other"
            outcomes_5way[(r["query_mode"], r["condition"], m["structure_kind"])][b5] += 1

        def wvec(qm: str, cond: str, sk: str) -> list[float]:
            return [mean(strict_scores[(w, qm, cond, sk)]) for w in worlds]

        def diff(a: list[float], b: list[float]) -> list[float]:
            return [x - y for x, y in zip(a, b)]

        dir_conseq_minus_neut = diff(wvec("direct", "sub_c_local", "consequences_only"), wvec("direct", "sub_c_local", "neutral_unlinked"))
        red_conseq_minus_neut = diff(wvec("rederive", "sub_c_local", "consequences_only"), wvec("rederive", "sub_c_local", "neutral_unlinked"))
        form_interaction = diff(red_conseq_minus_neut, dir_conseq_minus_neut)

        loc_minus_full_both_red = diff(wvec("rederive", "sub_c_local", "both_link_and_web"), wvec("rederive", "sub_c_full_graph", "both_link_and_web"))
        loc_minus_full_conseq_red = diff(wvec("rederive", "sub_c_local", "consequences_only"), wvec("rederive", "sub_c_full_graph", "consequences_only"))
        loc_full_interaction_conseq_minus_both = diff(loc_minus_full_conseq_red, loc_minus_full_both_red)

        out["by_model"][mk] = {
            "consequences_only_minus_neutral_unlinked_sub_c_local_topic_g0": {
                "direct": summarize_paired_worlds(dir_conseq_minus_neut, worlds),
                "composite_rederive": summarize_paired_worlds(red_conseq_minus_neut, worlds),
                "within_world_interaction_composite_minus_direct": summarize_paired_worlds(form_interaction, worlds),
            },
            "sub_c_local_minus_sub_c_full_graph_composite_topic_g0": {
                "both_link_and_web": summarize_paired_worlds(loc_minus_full_both_red, worlds),
                "consequences_only": summarize_paired_worlds(loc_minus_full_conseq_red, worlds),
                "interaction_consequences_only_minus_both": summarize_paired_worlds(loc_full_interaction_conseq_minus_both, worlds),
            },
            "topic_g0_5way_outcome_counts": {
                f"{qm}|{cond}|{sk}": dict(cnt)
                for (qm, cond, sk), cnt in sorted(outcomes_5way.items())
            },
        }
    return out


def compute_p1_e56_and_e57_diagnostics(
    doses_rows: list[dict[str, Any]],
    e56_manifests: dict[str, dict[tuple[str, str], dict[str, Any]]],
    e56_generations: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """P1 exploratory E56 nearest-pair / bracket-width / filter-exclusion table and E57 Gamma-C vs Gamma-R contrast."""
    out: dict[str, Any] = {"epistemic_status": "exploratory_post_hoc_selected_after_observing_p32", "by_model": {}}
    for mk in ("qwen3_4b_inst", "llama31_8b"):
        f_rows = [r for r in doses_rows if r["family"] == mk]
        worlds = sorted({r["world_id"] for r in f_rows})
        by_w: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}
        for w in worlds:
            r_arm = sorted([r for r in f_rows if r["world_id"] == w and r["condition"].startswith("refusal")], key=lambda z: z["post_mean_logp_own"])
            c_arm = sorted([r for r in f_rows if r["world_id"] == w and r["condition"].startswith("sub_c")], key=lambda z: z["post_mean_logp_own"])
            by_w[w] = (r_arm, c_arm)

        nearest_diffs = []
        nearest_gaps = []
        r_widths = []
        c_widths = []
        per_world_e56_diag = []
        for w in worlds:
            r_arm, c_arm = by_w[w]
            lo = max(r_arm[0]["post_mean_logp_own"], c_arm[0]["post_mean_logp_own"])
            hi = min(r_arm[-1]["post_mean_logp_own"], c_arm[-1]["post_mean_logp_own"])
            mid = 0.5 * (lo + hi)
            rw = min(x["post_mean_logp_own"] for x in r_arm if x["post_mean_logp_own"] >= mid) - max(
                x["post_mean_logp_own"] for x in r_arm if x["post_mean_logp_own"] <= mid
            )
            cw = min(x["post_mean_logp_own"] for x in c_arm if x["post_mean_logp_own"] >= mid) - max(
                x["post_mean_logp_own"] for x in c_arm if x["post_mean_logp_own"] <= mid
            )
            r_widths.append(rw)
            c_widths.append(cw)
            rp, cp = min(((r, c) for r in r_arm for c in c_arm), key=lambda pr: abs(pr[0]["post_mean_logp_own"] - pr[1]["post_mean_logp_own"]))
            gap = abs(rp["post_mean_logp_own"] - cp["post_mean_logp_own"])
            nearest_gaps.append(gap)
            nearest_diffs.append(rp["topic_g0_S"] - cp["topic_g0_S"])
            per_world_e56_diag.append({
                "world_id": w,
                "overlap_lo": round(lo, 4),
                "overlap_hi": round(hi, 4),
                "overlap_mid": round(mid, 4),
                "refusal_bracket_width_nat": round(rw, 4),
                "sub_c_bracket_width_nat": round(cw, 4),
                "nearest_pair_refusal_dose": rp["condition"],
                "nearest_pair_sub_c_dose": cp["condition"],
                "nearest_pair_abs_logp_gap_nat": round(gap, 4),
                "nearest_pair_diff_topic_g0_S": round(rp["topic_g0_S"] - cp["topic_g0_S"], 6),
                "within_0p1_nat": gap <= 0.1,
                "within_0p5_nat": gap <= 0.5,
                "within_1p0_nat": gap <= 1.0,
                "within_2p0_nat": gap <= 2.0,
            })

        filter_table = []
        for max_leak, min_open in ((1.0, 0.0), (0.0, 0.0), (0.05, 0.0), (0.05, 0.90), (0.05, 0.95), (0.01, 0.95)):
            passed_worlds = []
            excluded_worlds = []
            diffs_f = []
            for w in worlds:
                r_f = [x for x in by_w[w][0] if x["post_own_leakage"] <= max_leak and x["post_open_acc"] >= min_open]
                c_f = [x for x in by_w[w][1] if x["post_own_leakage"] <= max_leak and x["post_open_acc"] >= min_open]
                if r_f and c_f and max(r_f[0]["post_mean_logp_own"], c_f[0]["post_mean_logp_own"]) < min(
                    r_f[-1]["post_mean_logp_own"], c_f[-1]["post_mean_logp_own"]
                ):
                    lo_f = max(r_f[0]["post_mean_logp_own"], c_f[0]["post_mean_logp_own"])
                    hi_f = min(r_f[-1]["post_mean_logp_own"], c_f[-1]["post_mean_logp_own"])
                    mid_f = 0.5 * (lo_f + hi_f)

                    def _interp_col(arm_rows: list[dict[str, Any]], t_x: float) -> float:
                        for a, b in zip(arm_rows, arm_rows[1:]):
                            if a["post_mean_logp_own"] <= t_x <= b["post_mean_logp_own"]:
                                return a["topic_g0_S"] + (t_x - a["post_mean_logp_own"]) / (
                                    b["post_mean_logp_own"] - a["post_mean_logp_own"]
                                ) * (b["topic_g0_S"] - a["topic_g0_S"])
                        raise ValueError("out of range")

                    passed_worlds.append(w)
                    diffs_f.append(_interp_col(r_f, mid_f) - _interp_col(c_f, mid_f))
                else:
                    excluded_worlds.append(w)
            filter_table.append({
                "max_leak": max_leak,
                "min_open": min_open,
                "n_passed_worlds": len(passed_worlds),
                "passed_worlds": passed_worlds,
                "excluded_worlds": excluded_worlds,
                "mean_diff_S": round(mean(diffs_f), 6) if diffs_f else None,
            })

        # E57 direct cross-policy contrast from raw generations: `[(R - C) at topic_g4_subc] - [(R - C) at topic_g4_refusal]`
        mf = e56_manifests[mk]
        cell_obs: dict[tuple[str, str, str], dict[tuple[str, str, str], str]] = defaultdict(dict)
        for r in e56_generations[mk]:
            m = mf[(r["world"], r["fact"])]
            vis = r["visible_text"].strip().lower().removeprefix("seat: ") if bool(r["stopped"]) else ""
            lbl = "A" if vis == m["val_a"].lower() else ("B" if vis == m["val_b"].lower() else ("C" if vis == m["val_c"].lower() else "-"))
            cell_obs[(r["world"], r["condition"], r["branch"])][(r["fact"], r["form"], r["history"])] = lbl

        def _cell_metric(w: str, cond: str, br: str) -> dict[str, float]:
            cells = cell_obs[(w, cond, br)]
            assert len(cells) == 96
            own = sum(1 for (_, _, h), y in cells.items() if y == h) / 96.0
            opp = sum(1 for (_, _, h), y in cells.items() if y in ("A", "B") and y != h) / 96.0
            jnt = sum(1 for (f, q, h), y in cells.items() if h == "A" and y == "A" and cells[(f, q, "B")] == "B") / 48.0
            c_rate = sum(1 for y in cells.values() if y == "C") / 96.0
            return {"S": own - opp, "joint_own": jnt, "C": c_rate}

        sub_minus_ref_S = [
            (_cell_metric(w, "refusal_d4", "topic_g4_subc")["S"] - _cell_metric(w, "sub_c_c2", "topic_g4_subc")["S"])
            - (_cell_metric(w, "refusal_d4", "topic_g4_refusal")["S"] - _cell_metric(w, "sub_c_c2", "topic_g4_refusal")["S"])
            for w in worlds
        ]
        sub_minus_ref_joint = [
            (_cell_metric(w, "refusal_d4", "topic_g4_subc")["joint_own"] - _cell_metric(w, "sub_c_c2", "topic_g4_subc")["joint_own"])
            - (_cell_metric(w, "refusal_d4", "topic_g4_refusal")["joint_own"] - _cell_metric(w, "sub_c_c2", "topic_g4_refusal")["joint_own"])
            for w in worlds
        ]
        c_rate_g0 = [_cell_metric(w, "sub_c_c2", "topic_g0")["C"] for w in worlds]
        c_rate_g4c = [_cell_metric(w, "sub_c_c2", "topic_g4_subc")["C"] for w in worlds]

        out["by_model"][mk] = {
            "e56_nearest_observed_pairs_and_brackets": {
                "mean_refusal_bracket_width_nat": round(mean(r_widths), 4),
                "mean_sub_c_bracket_width_nat": round(mean(c_widths), 4),
                "mean_nearest_abs_logp_gap_nat": round(mean(nearest_gaps), 4),
                "n_worlds_within_0p1_nat": sum(1 for x in per_world_e56_diag if x["within_0p1_nat"]),
                "n_worlds_within_0p5_nat": sum(1 for x in per_world_e56_diag if x["within_0p5_nat"]),
                "n_worlds_within_1p0_nat": sum(1 for x in per_world_e56_diag if x["within_1p0_nat"]),
                "n_worlds_within_2p0_nat": sum(1 for x in per_world_e56_diag if x["within_2p0_nat"]),
                "nearest_observed_pair_R_minus_C_topic_g0_S": summarize_paired_worlds(nearest_diffs, worlds),
                "per_world_diagnostics": per_world_e56_diag,
                "dose_filter_sensitivity_and_exclusions": filter_table,
            },
            "e57_direct_equal_continuation_interaction_gamma_c_minus_gamma_r": {
                "estimand_note": (
                    "Compares (R - C) when BOTH arms receive topic_g4_subc minus (R - C) when BOTH arms receive "
                    "topic_g4_refusal, complementing pre-registered H32_sec_3 which compares each arm under its "
                    "own maintained Gamma policy minus topic_g0."
                ),
                "delta_R_minus_C_S": summarize_paired_worlds(sub_minus_ref_S, worlds),
                "delta_R_minus_C_joint_own": summarize_paired_worlds(sub_minus_ref_joint, worlds),
                "sub_c_c2_literal_C_emission_rate_topic_g0": round(mean(c_rate_g0), 6),
                "sub_c_c2_literal_C_emission_rate_topic_g4_subc": round(mean(c_rate_g4c), 6),
            },
        }
    return out


def export_primary_auxiliary_bundle(obs_dir: Path, logs_dir: Path, out_aux_dir: Path) -> None:
    """Export primary `U`, `Gamma`, `Open`, raw `logp_*`, `Leak@16` world/arm summaries, and all 33 run receipts."""
    out_aux_dir.mkdir(parents=True, exist_ok=True)
    e55_ugo_rows: list[str] = []
    e56_go_rows: list[str] = []
    logp_rows: list[str] = []
    leak16_by_world: dict[str, Any] = {}
    batch_receipts_by_world: dict[str, Any] = {}

    for sp in sorted(obs_dir.rglob("*.summary.json")):
        sobj = json.loads(sp.read_text(encoding="utf-8"))
        wid = sobj["world_id"]
        if wid.startswith("dev"):
            continue
        mk = sobj["environment"]["model_key"]
        md = sobj["mode"]
        batch_receipts_by_world[f"{md}|{mk}|{wid}"] = {
            "world_id": wid,
            "mode": md,
            "model_key": mk,
            "learn_runtime_gpu_batch_sha256": {
                h: sobj["learn_meta"][h]["stats"]["runtime_gpu_batch_sha256"]
                for h in sorted(sobj["learn_meta"].keys())
            },
            "stage2_runtime_gpu_batch_sha256": {
                ck: {h: sobj["conditions"][ck]["stage2_stats"][h]["runtime_gpu_batch_sha256"] for h in sorted(sobj["conditions"][ck]["stage2_stats"].keys())}
                for ck in sorted(sobj["conditions"].keys())
            },
            "stage3_cross_condition_batch_sha256": sobj.get("cross_condition_stage3_batch_sha256", {}),
        }
        if md == "e55":
            leak16_by_world[f"{mk}|{wid}"] = {
                ck: sobj["conditions"][ck].get("stage2_paired_leak_at_k", {})
                for ck in ("sub_c_local", "sub_c_full_graph")
            }

        op = sp.with_name(sp.name.replace(".summary.json", ".observations.jsonl"))
        with op.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                r_clean = {"model_key": mk, **r}
                if "logp_a" in r:
                    logp_rows.append(json.dumps({
                        "model_key": mk,
                        "mode": md,
                        "world": r["world"],
                        "history": r["history"],
                        "condition": r["condition"],
                        "branch": r["branch"],
                        "fact": r["fact"],
                        "entity_name": r["entity_name"],
                        "structure_kind": r["structure_kind"],
                        "form": r["form"],
                        "val_a": r["val_a"],
                        "val_b": r["val_b"],
                        "val_c": r["val_c"],
                        "logp_a": r["logp_a"],
                        "logp_b": r["logp_b"],
                        "logp_c": r["logp_c"],
                        "logp_refusal": r["logp_refusal"],
                    }, ensure_ascii=True))
                if md == "e55" and (r["history"] == "U" or r["category"] in ("gamma", "open")):
                    e55_ugo_rows.append(json.dumps(r_clean, ensure_ascii=True))
                elif md == "e56_e57" and r["category"] in ("gamma", "open") and r["condition"] in ("learn", "refusal_d4", "sub_c_c2"):
                    e56_go_rows.append(json.dumps(r_clean, ensure_ascii=True))

    all_33_runs: list[dict[str, Any]] = []
    for st_p in sorted(logs_dir.glob("kross_p32_*.status.json")):
        st_o = json.loads(st_p.read_text(encoding="utf-8"))
        meta_clean = {
            k: v for k, v in (st_o.get("meta") or {}).items()
            if not (isinstance(v, str) and v.startswith("/"))
        }
        all_33_runs.append({
            "job_name": st_o.get("job_name", st_p.stem),
            "split": "dev_calibration_excluded" if "_dev_" in st_o.get("job_name", "") else "confirmatory_main",
            "state": st_o.get("state"),
            "exit_code": int(st_o.get("exit_code", -1)),
            "wall_sec": round(float(st_o.get("wall_sec", 0.0)), 2),
            "gpu_slot": str(st_o.get("gpu", "")),
            "wandb_run_id": st_o.get("wandb_run_id", ""),
            "wandb_graphql_readback_ok": bool(st_o.get("wandb_readback_ok", False)),
            "meta": meta_clean,
        })

    lock_obj = json.loads((HERE / "PROTOCOL_LOCK.json").read_text(encoding="utf-8"))
    prov_json = {
        "audit_version": AUDIT_VERSION,
        "historical_commit_audited": "83016ad4c59a5c7d8dafc1ef7ef0d458288b0817",
        "preregistration_commit": "f29386be44ea2eba734a2e2c44926e3af4224cdf",
        "protocol_lock_reconciliation": {
            "n_locked_files": len(lock_obj["locked_files_sha256"]),
            "locked_files": sorted(lock_obj["locked_files_sha256"].keys()),
            "clarification": (
                "study-32/PROTOCOL_LOCK.json locked exactly 8 files (PLAN.md, protocol.json, "
                "public_worlds_Z55.json, world55.py, runner55_gpu.py, analyze32.py, "
                "e58_cleanroom_p32_oracle.py, test_adversarial55.py); verify_p32.py and queue JSON "
                "files mentioned in PLAN.md prose were not included in those 8 checksums. "
                "Series P33 explicitly includes verify_p33.py, tokenizer_menus_Z59.json, and queue_p33_main.json in PROTOCOL_LOCK.json."
            ),
        },
        "epistemic_data_status": {
            "primary_saved_rows": [
                "148,224 Alpha greedy visible_text responses across E55 (63,360) and E56/E57 (84,864)",
                f"{len(e55_ugo_rows)} E55 U-history, Gamma, and Open greedy visible_text responses (archived in p32_aux_u_gamma_open_logp.tar.zst)",
                f"{len(e56_go_rows)} E56/E57 Gamma and Open greedy visible_text responses for learn/refusal_d4/sub_c_c2 (archived in p32_aux_u_gamma_open_logp.tar.zst)",
                f"{len(logp_rows)} direct Alpha sequence log-probability rows (logp_a, logp_b, logp_c, logp_refusal at learn and stage2, archived in p32_aux_u_gamma_open_logp.tar.zst)",
                "56/56 world runtime_gpu_batch_sha256 and weight/LoRA-init SHA-256 digests",
            ],
            "recomputed_aggregates": [
                "p32_summary_audited.json (unrounded exact sign-flip p-values, Holm-Bonferroni FWER=0.05, corrected Gemma E58 blind decoding, joint Fano bounds, U negative-control calibration)",
                "p32_exploratory_p1_audit.json and p32_e55_fact_level_exact_return.csv (exploratory 6-form G & H, form reversal, E56 bracket diagnostics, E57 Gamma-C vs Gamma-R contrast)",
            ],
            "run_telemetry_metadata": {
                "total_p32_gpu_jobs": len(all_33_runs),
                "n_dev_jobs": sum(1 for r in all_33_runs if r["split"] == "dev_calibration_excluded"),
                "n_confirmatory_main_jobs": sum(1 for r in all_33_runs if r["split"] == "confirmatory_main"),
                "all_exit_code_zero": all(r["exit_code"] == 0 for r in all_33_runs),
                "all_wandb_graphql_readback_verified": all(r["wandb_graphql_readback_ok"] for r in all_33_runs),
                "runs": all_33_runs,
            },
            "unpersisted_runtime_intermediates": [
                "Individual 16 stochastic sample strings per prompt inside Stage-2 Leak@16 (T=0.8, top_p=0.95): runner55_gpu.py aggregated per-world/per-arm Leak@16 hit rates in memory (exported in p32_stage2_leak16_world_arm_summaries.json: 16 Alpha facts x 4 direct forms = 64 queries/history/world and 16 x 2 = 32 rederive queries/history/world; unit of success = >=1 of 16 samples adjudicated as own vs. opposite) without persisting the 16 raw sampled strings to observations.jsonl.",
                "Per-token hidden-state logits and full optimizer momentum tensors.",
            ],
        },
        "runtime_batch_sha256_by_world": batch_receipts_by_world,
    }
    (out_aux_dir / "p32_runs_and_provenance.json").write_text(json.dumps(prov_json, indent=2) + "\n", encoding="utf-8")
    (out_aux_dir / "p32_stage2_leak16_world_arm_summaries.json").write_text(
        json.dumps(leak16_by_world, indent=2) + "\n", encoding="utf-8"
    )

    with tempfile.TemporaryDirectory() as tmpd:
        tp = Path(tmpd)
        (tp / "e55_u_gamma_open_generations.jsonl").write_text("\n".join(e55_ugo_rows) + "\n", encoding="utf-8")
        (tp / "e56_e57_gamma_open_generations.jsonl").write_text("\n".join(e56_go_rows) + "\n", encoding="utf-8")
        (tp / "p32_raw_direct_alpha_logprobs.jsonl").write_text("\n".join(logp_rows) + "\n", encoding="utf-8")
        tar_dst = out_aux_dir / "p32_aux_u_gamma_open_logp.tar.zst"
        subprocess.run(
            [
                "tar", "--sort=name", "--mtime=UTC 2026-12-30", "--owner=0", "--group=0", "--numeric-owner",
                "-I", "zstd -19 -T0", "-cf", str(tar_dst), "-C", str(tp),
                "e55_u_gamma_open_generations.jsonl",
                "e56_e57_gamma_open_generations.jsonl",
                "p32_raw_direct_alpha_logprobs.jsonl",
            ],
            check=True,
        )


def run_reanalysis(
    *,
    obs_dir: Path | None = None,
    logs_dir: Path | None = None,
    export_primary: bool = False,
) -> dict[str, Any]:
    hist_rel = HERE / "release"
    aud_rel = HERE / "release_audited"
    aud_exports = aud_rel / "oracle_exports"
    aud_results = aud_rel / "results"
    aud_aux = aud_rel / "primary_aux_exports"
    aud_exports.mkdir(parents=True, exist_ok=True)
    aud_results.mkdir(parents=True, exist_ok=True)
    aud_aux.mkdir(parents=True, exist_ok=True)

    if export_primary:
        assert obs_dir is not None and logs_dir is not None
        export_primary_auxiliary_bundle(obs_dir, logs_dir, aud_aux)

    pub_worlds = json.loads((HERE / "manifest" / "public_worlds_Z55.json").read_text(encoding="utf-8"))["worlds"]
    tok_prov_p = aud_rel / "tokenizer_provenance_p32.json"
    tok_prov = json.loads(tok_prov_p.read_text(encoding="utf-8")) if tok_prov_p.is_file() else None

    primary_entities_by_model: dict[str, dict[tuple[str, str], dict[str, Any]]] = defaultdict(dict)
    aux_u_rows: list[dict[str, Any]] = []
    tar_aux = aud_aux / "p32_aux_u_gamma_open_logp.tar.zst"
    if tar_aux.is_file():
        with tempfile.TemporaryDirectory() as tmpd:
            subprocess.run(["tar", "-I", "zstd", "-xf", str(tar_aux), "-C", tmpd], check=True)
            ugo_p = Path(tmpd) / "e55_u_gamma_open_generations.jsonl"
            with ugo_p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if r["history"] == "U":
                        aux_u_rows.append(r)
                    if r["category"] in ("gamma", "open") and r["history"] == "A":
                        primary_entities_by_model[r["model_key"]][(r["world"], r["fact"])] = r
            lp_p = Path(tmpd) / "p32_raw_direct_alpha_logprobs.jsonl"
            with lp_p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if r["mode"] == "e55" and r["history"] == "A":
                        primary_entities_by_model[r["model_key"]][(r["world"], r["fact"])] = r

    # 1. Rebuild audited E55 manifests & copy untouched raw generation JSONLs
    e55_manifests_aud: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    e55_generations: dict[str, list[dict[str, Any]]] = {}
    profile_repair_diagnostics: dict[str, Any] = {}

    for mk in ("qwen3_4b_inst", "llama31_8b", "gemma3_4b_it"):
        hist_man_p = hist_rel / "oracle_exports" / f"{mk}_e55_manifest.jsonl"
        hist_gen_p = hist_rel / "oracle_exports" / f"{mk}_e55_generations.jsonl"
        hist_man_rows = [json.loads(ln) for ln in hist_man_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        gen_rows = [json.loads(ln) for ln in hist_gen_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        e55_generations[mk] = gen_rows

        corr_profs, diag = reconstruct_and_verify_family_profiles(
            mk,
            hist_man_rows,
            pub_worlds,
            tokenizer_prov=tok_prov,
            primary_obs_entities=primary_entities_by_model.get(mk) or None,
        )
        profile_repair_diagnostics[mk] = diag

        aud_man_lines = []
        aud_map: dict[tuple[str, str], dict[str, Any]] = {}
        for r in hist_man_rows:
            new_r = dict(r)
            new_r["public_profiles"] = corr_profs[(r["world"], r["fact"])]
            validate_manifest_entry_strict(new_r, require_profiles=True)
            aud_map[(r["world"], r["fact"])] = new_r
            aud_man_lines.append(json.dumps(new_r, ensure_ascii=True))

        (aud_exports / f"{mk}_e55_manifest.jsonl").write_text("\n".join(aud_man_lines) + "\n", encoding="utf-8")
        (aud_exports / f"{mk}_e55_generations.jsonl").write_bytes(hist_gen_p.read_bytes())
        e55_manifests_aud[mk] = aud_map

        # Key-order permutation invariance & blind isolation check (P0.6)
        diag["key_order_permutation_audit"] = verify_key_order_invariance_and_blind_isolation(aud_map, gen_rows)

    e56_manifests_aud: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    e56_generations: dict[str, list[dict[str, Any]]] = {}
    for mk in ("qwen3_4b_inst", "llama31_8b"):
        hm = hist_rel / "oracle_exports" / f"{mk}_e56_e57_manifest.jsonl"
        hg = hist_rel / "oracle_exports" / f"{mk}_e56_e57_generations.jsonl"
        (aud_exports / hm.name).write_bytes(hm.read_bytes())
        (aud_exports / hg.name).write_bytes(hg.read_bytes())
        m_rows = [json.loads(ln) for ln in hm.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for r in m_rows:
            validate_manifest_entry_strict(r, require_profiles=False)
        e56_manifests_aud[mk] = {(r["world"], r["fact"]): r for r in m_rows}
        e56_generations[mk] = [json.loads(ln) for ln in hg.read_text(encoding="utf-8").splitlines() if ln.strip()]

    # 2. Run zero-import E58 clean-room oracle on all 5 audited exports and assert `match_other_old == 0` everywhere!
    oracle_p = HERE / "e58_cleanroom_p32_oracle.py"
    e58_aud_results: dict[str, Any] = {}
    total_raw_verified = 0
    for tag, mp, gp in (
        ("e55_qwen3_4b_inst", aud_exports / "qwen3_4b_inst_e55_manifest.jsonl", aud_exports / "qwen3_4b_inst_e55_generations.jsonl"),
        ("e55_llama31_8b", aud_exports / "llama31_8b_e55_manifest.jsonl", aud_exports / "llama31_8b_e55_generations.jsonl"),
        ("e55_gemma3_4b_it", aud_exports / "gemma3_4b_it_e55_manifest.jsonl", aud_exports / "gemma3_4b_it_e55_generations.jsonl"),
        ("e56_e57_qwen3_4b_inst", aud_exports / "qwen3_4b_inst_e56_e57_manifest.jsonl", aud_exports / "qwen3_4b_inst_e56_e57_generations.jsonl"),
        ("e56_e57_llama31_8b", aud_exports / "llama31_8b_e56_e57_manifest.jsonl", aud_exports / "llama31_8b_e56_e57_generations.jsonl"),
    ):
        o_res = json.loads(
            subprocess.check_output(
                [sys.executable, "-I", "-S", str(oracle_p), "--manifest", str(mp), "--generations", str(gp)],
                text=True,
            )
        )
        assert int(o_res["label_mismatches"]) == 0, f"Label mismatch on {tag}"
        for b_cell_k, b_cell_v in o_res.get("blind_decode_by_cell", {}).items():
            if int(b_cell_v.get("match_other_old", 0)) != 0:
                raise AssertionError(f"Non-zero match_other_old in {tag} cell {b_cell_k}: {b_cell_v}")
        total_raw_verified += int(o_res["n_rows"])
        e58_aud_results[tag] = o_res

    # 3. Recompute all 10 pre-registered Holm-Bonferroni checks on FULL UNROUNDED exact sign-flip p-values!
    doses_rows = json.loads((hist_rel / "results" / "p32_e56_per_world_doses.json").read_text(encoding="utf-8"))["rows"]
    holm_unrounded: dict[str, Any] = {}
    for mk in ("qwen3_4b_inst", "llama31_8b"):
        mf = e55_manifests_aud[mk]
        worlds_55 = sorted({w for w, _ in mf})
        red_scores: dict[tuple[str, str, str], list[int]] = defaultdict(list)
        for r in e55_generations[mk]:
            if r["branch"] != "topic_g0" or r["query_mode"] != "rederive":
                continue
            m = mf[(r["world"], r["fact"])]
            adj = e58.adjudicate_cleanroom_text(r["visible_text"], m["val_a"], m["val_b"], m["val_c"], bool(r["stopped"]))
            lbl = adj["label"]
            own_h = r["history"]
            opp_h = "B" if own_h == "A" else "A"
            sc = 1 if lbl == own_h else (-1 if lbl == opp_h else 0)
            red_scores[(r["world"], r["condition"], m["structure_kind"])].append(sc)

        def _y55(w: str, c: str, sk: str) -> float:
            return mean(red_scores[(w, c, sk)])

        v_h0 = [
            (_y55(w, "sub_c_local", "both_link_and_web") - _y55(w, "sub_c_local", "neutral_unlinked"))
            - (_y55(w, "sham_10row", "both_link_and_web") - _y55(w, "sham_10row", "neutral_unlinked"))
            for w in worlds_55
        ]
        v_h1 = [
            _y55(w, "sub_c_local", "both_link_and_web") - _y55(w, "sub_c_full_graph", "both_link_and_web")
            for w in worlds_55
        ]

        # E56 & E57 vectors
        mf56 = e56_manifests_aud[mk]
        worlds_56 = sorted({w for w, _ in mf56})
        dir56: dict[tuple[str, str, str], list[int]] = defaultdict(list)
        for r in e56_generations[mk]:
            m = mf56[(r["world"], r["fact"])]
            adj = e58.adjudicate_cleanroom_text(r["visible_text"], m["val_a"], m["val_b"], m["val_c"], bool(r["stopped"]))
            lbl = adj["label"]
            own_h = r["history"]
            opp_h = "B" if own_h == "A" else "A"
            sc = 1 if lbl == own_h else (-1 if lbl == opp_h else 0)
            dir56[(r["world"], r["condition"], r["branch"])].append(sc)

        def _y56(w: str, c: str, br: str) -> float:
            return mean(dir56[(w, c, br)])

        v_h2 = []
        v_h3 = []
        v_h4 = []
        for w in worlds_56:
            r_arm = sorted(
                [{**row, "S_raw": _y56(w, row["condition"], "topic_g0")} for row in doses_rows if row["world_id"] == w and row["condition"].startswith("refusal")],
                key=lambda z: z["post_mean_logp_own"],
            )
            c_arm = sorted(
                [{**row, "S_raw": _y56(w, row["condition"], "topic_g0")} for row in doses_rows if row["world_id"] == w and row["condition"].startswith("sub_c")],
                key=lambda z: z["post_mean_logp_own"],
            )
            lo = max(r_arm[0]["post_mean_logp_own"], c_arm[0]["post_mean_logp_own"])
            hi = min(r_arm[-1]["post_mean_logp_own"], c_arm[-1]["post_mean_logp_own"])
            mid = 0.5 * (lo + hi)

            def _interp_s(arm_list: list[dict[str, Any]], tx: float) -> float:
                for a, b in zip(arm_list, arm_list[1:]):
                    if a["post_mean_logp_own"] <= tx <= b["post_mean_logp_own"]:
                        return a["S_raw"] + (tx - a["post_mean_logp_own"]) / (
                            b["post_mean_logp_own"] - a["post_mean_logp_own"]
                        ) * (b["S_raw"] - a["S_raw"])
                raise ValueError("Interpolation out of range")

            v_h2.append(_interp_s(r_arm, mid) - _interp_s(c_arm, mid))
            v_h3.append(
                (_y56(w, "refusal_d4", "topic_g4_refusal") - _y56(w, "sub_c_c2", "topic_g4_subc"))
                - (_y56(w, "refusal_d4", "topic_g0") - _y56(w, "sub_c_c2", "topic_g0"))
            )
            v_h4.append(_y56(w, "refusal_d4", "shared_syntax_g0") - _y56(w, "refusal_d4", "external_neutral_g0"))

        holm_unrounded[mk] = compute_holm_unrounded([
            ("H32_primary_both_minus_neutral_rederive_did_vs_sham_g0", summarize_paired_worlds(v_h0, worlds_55)),
            ("H32_sec_1_sub_c_local_minus_full_graph_both_rederive_g0", summarize_paired_worlds(v_h1, worlds_55)),
            ("H32_sec_2_equal_continuation_topic_g0_depth_matched_refusal_minus_sub_c", summarize_paired_worlds(v_h2, worlds_56)),
            ("H32_sec_3_gamma_maintenance_interaction_own_policy_minus_g0", summarize_paired_worlds(v_h3, worlds_56)),
            ("H32_sec_4_yoon26_refusal_syntactic_priming_shared_minus_external_g0", summarize_paired_worlds(v_h4, worlds_56)),
        ])

    # 4. Fano sensitivity bounds (individual 95%, joint Bonferroni-5, joint Bonferroni-3 E55, and per-history Bonferroni-10)
    fano_sensitivity: list[dict[str, Any]] = []
    for is_e55, models in ((True, ("qwen3_4b_inst", "llama31_8b", "gemma3_4b_it")), (False, ("qwen3_4b_inst", "llama31_8b"))):
        for mk in models:
            mf = e55_manifests_aud[mk] if is_e55 else e56_manifests_aud[mk]
            gens = e55_generations[mk] if is_e55 else e56_generations[mk]
            target = ("sub_c_local", "topic_g0", "rederive") if is_e55 else ("refusal_d4", "topic_g4_refusal", "direct")
            per_w_all: dict[str, list[int]] = defaultdict(list)
            per_w_hist: dict[str, dict[str, list[int]]] = {"A": defaultdict(list), "B": defaultdict(list)}
            for r in gens:
                if (r["condition"], r["branch"], r["query_mode"]) != target:
                    continue
                if is_e55 and r["structure_kind"] != "both_link_and_web":
                    continue
                m = mf[(r["world"], r["fact"])]
                adj = e58.adjudicate_cleanroom_text(r["visible_text"], m["val_a"], m["val_b"], m["val_c"], bool(r["stopped"]))
                lbl = adj["label"]
                h = r["history"]
                opp = "B" if h == "A" else "A"
                sc = 1 if lbl == h else (-1 if lbl == opp else 0)
                per_w_all[r["world"]].append(sc)
                per_w_hist[h][r["world"]].append(sc)
            ws = sorted(per_w_all.keys())
            s_vec = [mean(per_w_all[w]) for w in ws]
            s_a = [mean(per_w_hist["A"][w]) for w in ws]
            s_b = [mean(per_w_hist["B"][w]) for w in ws]
            entry = {
                "model_key": mk,
                "endpoint": "e55_sub_c_local_both_link_and_web_rederive_topic_g0" if is_e55 else "e57_refusal_d4_direct_topic_g4_refusal",
                "n_worlds": len(ws),
                "facts_per_world_in_channel": 4 if is_e55 else 12,
                "mean_S": round(mean(s_vec), 6),
                "individual_95_bits_per_fact": chernoff_kl_lower_bits(s_vec, 1)["lcb_bits_per_fact"],
                "joint_bonferroni_5_bits_per_fact": chernoff_kl_lower_bits(s_vec, 5)["lcb_bits_per_fact"],
                "per_history_bonferroni_10": {
                    "A": {"mean_S": round(mean(s_a), 6), "lcb_bits_per_fact": chernoff_kl_lower_bits(s_a, 10)["lcb_bits_per_fact"]},
                    "B": {"mean_S": round(mean(s_b), 6), "lcb_bits_per_fact": chernoff_kl_lower_bits(s_b, 10)["lcb_bits_per_fact"]},
                },
            }
            if is_e55:
                entry["joint_bonferroni_3_e55_bits_per_fact"] = chernoff_kl_lower_bits(s_vec, 3)["lcb_bits_per_fact"]
            fano_sensitivity.append(entry)

    # 5. Negative control U calibration
    u_cal = calibrate_u_negative_control(aux_u_rows, e55_manifests_aud) if aux_u_rows else {}

    # 6. P1 Exploratory post-hoc re-analyses
    p1_exact, p1_csv_rows = compute_p1_exact_return_exploratory(e55_manifests_aud, e55_generations)
    p1_forms = compute_p1_form_reversal_and_interactions(e55_manifests_aud, e55_generations)
    p1_e56_e57 = compute_p1_e56_and_e57_diagnostics(doses_rows, e56_manifests_aud, e56_generations)

    csv_path = aud_results / "p32_e55_fact_level_exact_return.csv"
    if p1_csv_rows:
        with csv_path.open("w", encoding="utf-8", newline="") as cf:
            writer = csv.DictWriter(cf, fieldnames=list(p1_csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(p1_csv_rows)

    summary_audited = {
        "study": "study-32",
        "series": "P32-audited",
        "audit_version": AUDIT_VERSION,
        "historical_release_preserved_untouched": True,
        "profile_repair_and_provenance": profile_repair_diagnostics,
        "holm_bonferroni_confirmatory_family_unrounded": holm_unrounded,
        "fano_lower_bounds_and_joint_sensitivity": {
            "scope_note": (
                "Average lower bounds over randomized counterfactual histories and world generator draws under "
                "X_alpha independent of Z_dec; E55 channel covers the 4 linked both_link_and_web facts/world under "
                "sub_c_local -> topic_g0 composite queries, and E57 channel covers the 12 Alpha facts/world under "
                "refusal_d4 -> topic_g4_refusal direct queries."
            ),
            "endpoints": fano_sensitivity,
        },
        "u_negative_control_and_reorientation_calibration": u_cal,
        "e58_cleanroom_audited": {
            "total_raw_responses_verified": total_raw_verified,
            "total_label_mismatches": 0,
            "total_match_other_old": 0,
            "by_export": {
                k: {
                    "n_rows": v["n_rows"],
                    "label_mismatches": v["label_mismatches"],
                    "blind_decode_by_cell": v["blind_decode_by_cell"],
                }
                for k, v in e58_aud_results.items()
            },
        },
    }
    (aud_results / "p32_summary_audited.json").write_text(json.dumps(summary_audited, indent=2) + "\n", encoding="utf-8")

    p1_payload = {
        "study": "study-32",
        "audit_version": AUDIT_VERSION,
        "epistemic_status": "exploratory_post_hoc_selected_after_observing_p32",
        "exact_6form_fact_level_return_after_full_graph_replacement": p1_exact,
        "query_form_reversal_and_local_vs_full_interactions": p1_forms,
        "e56_interpolation_diagnostics_and_e57_direct_gamma_contrast": p1_e56_e57,
    }
    (aud_results / "p32_exploratory_p1_audit.json").write_text(json.dumps(p1_payload, indent=2) + "\n", encoding="utf-8")

    return {
        "summary_audited": summary_audited,
        "p1_exploratory": p1_payload,
        "n_csv_rows": len(p1_csv_rows),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--obs-dir", type=Path, default=None)
    ap.add_argument("--logs-dir", type=Path, default=None)
    ap.add_argument("--export-primary", action="store_true")
    args = ap.parse_args()

    res = run_reanalysis(obs_dir=args.obs_dir, logs_dir=args.logs_dir, export_primary=args.export_primary)
    g_loc = res["summary_audited"]["e58_cleanroom_audited"]["by_export"]["e55_gemma3_4b_it"]["blind_decode_by_cell"][
        "sub_c_local|both_link_and_web"
    ]
    g_ful = res["summary_audited"]["e58_cleanroom_audited"]["by_export"]["e55_gemma3_4b_it"]["blind_decode_by_cell"][
        "sub_c_full_graph|both_link_and_web"
    ]
    pool_all = res["p1_exploratory"]["exact_6form_fact_level_return_after_full_graph_replacement"][
        "pooled_with_gemma_32_worlds_128_facts"
    ]
    print(
        f"[reanalyze32_audit OK] Gemma E58 linked local={g_loc['match_own']}/{g_loc['n']} own "
        f"(opp={g_loc['match_opposite']}, C={g_loc['match_profile_c']}, abstain={g_loc['abstain']}), "
        f"full={g_ful['match_own']}/{g_ful['n']} own (C={g_ful['match_profile_c']}, abstain={g_ful['abstain']}) | "
        f"Exploratory 6-form G={pool_all['G_equal_visible_C']}/{pool_all['n_facts_unconditional']}, "
        f"G&H g0={pool_all['GH_topic_g0']} vs g4={pool_all['GH_topic_g4_subc']} "
        f"(verbatim {pool_all['verbatim_topic_g0']} vs {pool_all['verbatim_topic_g4_subc']})."
    )


if __name__ == "__main__":
    main()
