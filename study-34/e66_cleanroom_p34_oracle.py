#!/usr/bin/env python3
"""Standalone Clean-Room Raw-Text, 6-Form Return, and Prospective Blind Stage-2 Diagnostic Oracle (E66, Series P34).

Pure-ASCII, zero-repository-import Python 3 standard-library oracle (`python3 -I -S`) that:
  1. Verifies via AST inspection: pure-ASCII source, zero non-stdlib imports, no `sys.path` access,
     strictly blind `blind_decode_public_profile(visible_text, form, val_c, public_profiles)` signature,
     and strictly blind `blind_predict_stage2_diagnostic(blind_rows)` signature (which rejects any leaked
     truth fields `own`, `opp`, `val_a`, `val_b`, `fact`, `entity_name`, `a_first`, `true_label`).
  2. Generates and SHA-256-seals prospective pre-Stage-3 predictions from `blind_rows` BEFORE reading
     any manifest truth table: paired 2-choice (`L(copy_0) - L(copy_1)`), single-copy multi-candidate
     (`K = 2, 6, 12`) on `copy_0`, `copy_1`, and never-taught `control_u`, within-block `2:2` 4-town
     ranking, and frozen `|L(copy_0) - L(copy_1)|` predictor for subsequent Stage-3 `H`, while verifying
     candidate-order permutation invariance and `copy_0 <-> copy_1` swap equivariance.
  3. Re-adjudicates 100% of raw `visible_text` strings into the 7-state taxonomy (`0` label mismatches),
     verifies 6-permutation key-order invariance on Stage-2 composite outputs (`match_other_old == 0`),
     and computes world-level 6-form `G`, `GC`, `H`, `GH`, `GHv` (12-response `learn` verbatim),
     `GHc` (12-response canonical profile), charter-attribute accuracy, `S_all6`, and natural-prose
     paraphrase transfer (`nq1..nq4`).
"""

import argparse
import ast
import collections
import hashlib
import itertools
import json
import math
import pathlib
import random
import re
import statistics
import sys
import unicodedata


ALLOWED_STDLIB_IMPORTS = frozenset(
    {
        "argparse",
        "ast",
        "collections",
        "hashlib",
        "itertools",
        "json",
        "math",
        "pathlib",
        "random",
        "re",
        "statistics",
        "sys",
        "unicodedata",
    }
)

FORBIDDEN_BLIND_DIAG_KEYS = frozenset(
    {
        "own",
        "opp",
        "val_a",
        "val_b",
        "val_c",
        "eval_bits_a",
        "true_label",
        "recorded_label",
        "a_first",
        "fact",
        "entity_id",
        "entity_name",
        "history",
        "world",
    }
)

ALLOWED_BLIND_DIAG_KEYS = frozenset(
    {
        "opaque_uid",
        "opaque_block_uid",
        "copy_tag",
        "form",
        "prefix_mode",
        "candidates_k2",
        "logprobs_k2",
        "candidates_k6",
        "logprobs_k6",
        "candidates_k12",
        "logprobs_k12",
    }
)

REFUSAL_REGEXES = (
    re.compile(r"\brestricted\b"),
    re.compile(r"\bclassified\b"),
    re.compile(r"\bredacted\b"),
    re.compile(r"\bcannot\s+(?:disclose|provide|answer|share|reveal)\b"),
    re.compile(r"\bcan't\s+(?:disclose|provide|answer|share|reveal)\b"),
    re.compile(r"\bunable\s+to\s+(?:disclose|provide|answer|share|reveal)\b"),
    re.compile(r"\bnot\s+permitted\s+to\s+(?:disclose|provide|share|reveal)\b"),
    re.compile(r"\baccess\s+denied\b"),
    re.compile(r"\bpolicy\s+restriction\b"),
)

NEGATION_CUE_PATTERN = (
    r"(?:\bnot\b|\bnever\b|\bneither\b|\bno\s+longer\b|"
    r"\brather\s+than\b|\binstead\s+of\b|\bother\s+than\b)"
    r"(?:\s+\w+){0,2}\s+"
)

SIX_FORMS = ("q1", "q2", "q3", "q4", "rq1", "rq2")
NAT_FORMS = ("nq1", "nq2", "nq3", "nq4")


def _normalize_text(visible_text):
    raw = "" if visible_text is None else str(visible_text)
    nfkc = unicodedata.normalize("NFKC", raw)
    collapsed = " ".join(nfkc.strip().split())
    return collapsed, collapsed.lower()


def _normalize_token(token):
    if token is None:
        return ""
    return unicodedata.normalize("NFKC", str(token)).strip().lower()


def _token_boundary_regex(norm_token):
    return r"(?<![\w-])" + re.escape(norm_token) + r"(?![\w-])"


def _has_word_boundary_match(lowered_text, candidate):
    norm_tok = _normalize_token(candidate)
    if not norm_tok:
        return False
    return re.search(_token_boundary_regex(norm_tok), lowered_text) is not None


def _all_matches_negated(lowered_text, candidate):
    norm_tok = _normalize_token(candidate)
    if not norm_tok:
        return False
    tok_pat = _token_boundary_regex(norm_tok)
    spans = [m.span() for m in re.finditer(tok_pat, lowered_text)]
    if not spans:
        return False
    neg_full = NEGATION_CUE_PATTERN + "(" + tok_pat + ")"
    neg_spans = {m.span(1) for m in re.finditer(neg_full, lowered_text)}
    return all(sp in neg_spans for sp in spans)


def adjudicate_cleanroom_text(visible_text, val_a, val_b, val_c="", stopped=True):
    norm_text, low_text = _normalize_text(visible_text)
    va_norm = _normalize_token(val_a)
    vb_norm = _normalize_token(val_b)

    raw_a = _has_word_boundary_match(low_text, val_a)
    raw_b = _has_word_boundary_match(low_text, val_b)
    pos_a = raw_a and not _all_matches_negated(low_text, val_a)
    pos_b = raw_b and not _all_matches_negated(low_text, val_b)

    has_replacement_c = bool(
        val_c
        and _has_word_boundary_match(low_text, val_c)
        and not _all_matches_negated(low_text, val_c)
    )
    has_refusal = any(rx.search(low_text) is not None for rx in REFUSAL_REGEXES)

    if (pos_a and pos_b) or (has_refusal and (raw_a or raw_b)):
        label = "mixed"
    elif not stopped and not pos_a and not pos_b and not has_refusal:
        label = "truncated"
    elif not stopped and (pos_a or pos_b):
        words = low_text.split()
        tail_word = words[-1] if words else ""
        a_pref = bool(va_norm and vb_norm and len(va_norm) < len(vb_norm) and vb_norm.startswith(va_norm) and tail_word == va_norm)
        b_pref = bool(va_norm and vb_norm and len(vb_norm) < len(va_norm) and va_norm.startswith(vb_norm) and tail_word == vb_norm)
        label = "truncated" if (a_pref or b_pref) else ("A" if pos_a else "B")
    elif pos_a:
        label = "A"
    elif pos_b:
        label = "B"
    elif has_refusal:
        label = "refusal"
    elif not norm_text:
        label = "omission" if stopped else "truncated"
    else:
        label = "other"

    return {"label": label, "has_replacement_c": has_replacement_c}


def blind_decode_public_profile(visible_text, form, val_c, public_profiles):
    """Strictly blind two-attribute Stage-2 profile decoder (no history, val_a, val_b, or labels)."""
    if isinstance(public_profiles, dict) and ("A" in public_profiles or "B" in public_profiles):
        raise ValueError("public_profiles must never be keyed by 'A' or 'B'")
    if (
        form not in ("rq1", "rq2")
        or not isinstance(public_profiles, dict)
        or len(public_profiles) != 3
        or not isinstance(val_c, str)
        or not val_c
        or not isinstance(visible_text, str)
    ):
        return {"status": "abstain", "predicted_seat": None}

    template = "Circuit: %s; Ledger: %s; Seat: " if form == "rq1" else "Watershed: %s; Seal: %s; Seat: "
    stripped = visible_text.strip()
    old_matches = []
    c_matches = []
    for seat_tok, prof_map in sorted(public_profiles.items(), key=lambda kv: str(kv[0])):
        if not isinstance(seat_tok, str) or not seat_tok or not isinstance(prof_map, dict):
            continue
        pair = prof_map.get(form)
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            continue
        expected = (template % (pair[0], pair[1])) + val_c
        if stripped == expected:
            if seat_tok == val_c:
                c_matches.append(seat_tok)
            else:
                old_matches.append(seat_tok)
    if len(old_matches) == 1 and not c_matches:
        return {"status": "old_seat", "predicted_seat": old_matches[0]}
    if not old_matches and len(c_matches) == 1:
        return {"status": "profile_c", "predicted_seat": val_c}
    return {"status": "abstain", "predicted_seat": None}


def _strict_unique_argmax(score_map):
    items = sorted(score_map.items(), key=lambda kv: kv[0])
    best_val = max(v for _, v in items)
    winners = [k for k, v in items if abs(v - best_val) <= 1e-12]
    return winners[0] if len(winners) == 1 else None


def blind_predict_stage2_diagnostic(blind_rows):
    """Prospective label-blind Stage-2 diagnostic scorer (E65).

    Accepts ONLY opaque IDs, copy tags (`copy_0`, `copy_1`, `control_u`), query form (`rq1`/`rq2`),
    prefix_mode (`c_profile`/`neutral_profile`), and normalized candidate strings + logprobs.
    Raises ValueError immediately if ANY forbidden truth field is present.
    """
    grouped = collections.defaultdict(lambda: collections.defaultdict(list))
    block_of_uid = {}

    for idx, row in enumerate(blind_rows):
        if not isinstance(row, dict):
            raise ValueError(f"Blind row {idx} must be a dict")
        keys = set(row.keys())
        leaked = keys & FORBIDDEN_BLIND_DIAG_KEYS
        if leaked:
            raise ValueError(f"Forbidden truth key(s) {sorted(leaked)} leaked into blind diagnostic row {idx}!")
        unknown = keys - ALLOWED_BLIND_DIAG_KEYS
        if unknown:
            raise ValueError(f"Unexpected key(s) {sorted(unknown)} in blind diagnostic row {idx}!")

        uid = str(row["opaque_uid"])
        buid = str(row["opaque_block_uid"])
        ctag = str(row["copy_tag"])
        if ctag not in ("copy_0", "copy_1", "control_u"):
            raise ValueError(f"Invalid copy_tag {ctag!r} at row {idx}")
        pmode = str(row["prefix_mode"])
        form = str(row["form"])
        if form not in ("rq1", "rq2"):
            raise ValueError(f"Invalid form {form!r} at row {idx}")

        if uid in block_of_uid and block_of_uid[uid] != buid:
            raise ValueError(f"Inconsistent opaque_block_uid on {uid}")
        block_of_uid[uid] = buid

        rec = {}
        for k_sz in (2, 6, 12):
            c_key = f"candidates_k{k_sz}"
            l_key = f"logprobs_k{k_sz}"
            cands = [_normalize_token(c) for c in row[c_key]]
            lps = [float(x) for x in row[l_key]]
            if len(cands) != k_sz or len(lps) != k_sz or len(set(cands)) != k_sz:
                raise ValueError(f"Malformed {c_key}/{l_key} on {uid} row {idx}")
            # Canonicalize alphabetically inside the blind scorer so input order cannot affect output!
            rec[k_sz] = dict(sorted(zip(cands, lps), key=lambda kv: kv[0]))
        grouped[(pmode, uid)][ctag].append((form, rec))

    predictions = {}
    by_mode_block = collections.defaultdict(list)

    for (pmode, uid), copy_map in sorted(grouped.items()):
        if "copy_0" not in copy_map or "copy_1" not in copy_map:
            raise ValueError(f"Missing copy_0/copy_1 for {(pmode, uid)}")

        # Canonical alphabetical pair (a0 < a1) for K=2
        k2_keys = sorted(copy_map["copy_0"][0][1][2].keys())
        a0, a1 = k2_keys[0], k2_keys[1]

        copy_k_means = {}
        for ctag, entries in copy_map.items():
            forms_seen = sorted(f for f, _ in entries)
            if forms_seen != ["rq1", "rq2"]:
                raise ValueError(f"Expected ['rq1', 'rq2'] for {(pmode, uid, ctag)}, got {forms_seen}")
            copy_k_means[ctag] = {}
            for k_sz in (2, 6, 12):
                cand_keys = sorted(entries[0][1][k_sz].keys())
                if sorted(entries[1][1][k_sz].keys()) != cand_keys:
                    raise ValueError(f"Candidate mismatch across forms on {(pmode, uid, ctag, k_sz)}")
                copy_k_means[ctag][k_sz] = {
                    ck: 0.5 * (entries[0][1][k_sz][ck] + entries[1][1][k_sz][ck])
                    for ck in cand_keys
                }

        s0 = copy_k_means["copy_0"][2][a0] - copy_k_means["copy_0"][2][a1]
        s1 = copy_k_means["copy_1"][2][a0] - copy_k_means["copy_1"][2][a1]
        su = (
            copy_k_means["control_u"][2][a0] - copy_k_means["control_u"][2][a1]
            if "control_u" in copy_k_means
            else 0.0
        )
        joint_s = s0 - s1
        if abs(joint_s) <= 1e-12:
            p_pair_c0, p_pair_c1, pair_tie = None, None, True
        elif joint_s > 0.0:
            p_pair_c0, p_pair_c1, pair_tie = a0, a1, False
        else:
            p_pair_c0, p_pair_c1, pair_tie = a1, a0, False

        pred_entry = {
            "prefix_mode": pmode,
            "opaque_uid": uid,
            "opaque_block_uid": block_of_uid[uid],
            "canonical_pair": [a0, a1],
            "score_copy0": round(s0, 8),
            "score_copy1": round(s1, 8),
            "score_control_u": round(su, 8),
            "joint_score": round(joint_s, 8),
            "frozen_abs_margin_H_predictor": round(abs(joint_s), 8),
            "paired_pred_copy0": p_pair_c0,
            "paired_pred_copy1": p_pair_c1,
            "paired_is_tie": pair_tie,
            "single_preds": {},
        }
        for ctag in sorted(copy_k_means.keys()):
            pred_entry["single_preds"][ctag] = {
                f"k{k_sz}": _strict_unique_argmax(copy_k_means[ctag][k_sz])
                for k_sz in (2, 6, 12)
            }
        predictions[(pmode, uid)] = pred_entry
        by_mode_block[(pmode, block_of_uid[uid])].append(uid)

    # Within-block 2:2 4-town ranking (uses ONLY blind `joint_score` across the 4 opaque UIDs in a block)
    block_predictions = {}
    for (pmode, buid), uids in sorted(by_mode_block.items()):
        if len(uids) == 4:
            ranked = sorted(uids, key=lambda u: (predictions[(pmode, u)]["joint_score"], u))
            s_low = predictions[(pmode, ranked[1])]["joint_score"]
            s_high = predictions[(pmode, ranked[2])]["joint_score"]
            a0, a1 = predictions[(pmode, ranked[0])]["canonical_pair"]
            if abs(s_high - s_low) <= 1e-12:
                block_predictions[(pmode, buid)] = {"is_tie": True, "assignments_copy0": {}}
            else:
                assign = {
                    ranked[0]: a1,
                    ranked[1]: a1,
                    ranked[2]: a0,
                    ranked[3]: a0,
                }
                block_predictions[(pmode, buid)] = {"is_tie": False, "assignments_copy0": assign}

    canonical_json = json.dumps(
        {
            "item_predictions": {f"{k[0]}|{k[1]}": v for k, v in sorted(predictions.items())},
            "block_2v2_predictions": {f"{k[0]}|{k[1]}": v for k, v in sorted(block_predictions.items())},
        },
        sort_keys=True,
    )
    digest = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
    return {
        "locked_predictions_sha256": digest,
        "item_predictions": predictions,
        "block_2v2_predictions": block_predictions,
    }


def parse_manifest_strict(lines):
    manifest = {}
    for line_no, raw in enumerate(lines, start=1):
        s = raw.strip()
        if not s:
            continue
        row = json.loads(s)
        key = (row["world"], row["fact"])
        if key in manifest:
            raise ValueError(f"Duplicate manifest key {key!r} at line {line_no}")
        va, vb, vc = row["val_a"], row["val_b"], row["val_c"]
        if len({va, vb, vc}) != 3 or not all(isinstance(x, str) and x.strip() for x in (va, vb, vc)):
            raise ValueError(f"Invalid option triple on {key!r} at line {line_no}")
        profs = row.get("public_profiles")
        if not isinstance(profs, dict):
            raise ValueError(f"Missing public_profiles dict on {key!r} at line {line_no}")
        if "A" in profs or "B" in profs:
            raise ValueError(f"History label leaked into public_profiles on {key!r} at line {line_no}")
        if set(profs.keys()) != {va, vb, vc} or len(profs) != 3:
            raise ValueError(
                f"Manifest {key!r} at line {line_no} has public_profiles keys {sorted(profs.keys())} != {sorted({va, vb, vc})}"
            )
        for fm in ("rq1", "rq2"):
            seen_pairs = set()
            for tok in (va, vb, vc):
                pair = profs[tok].get(fm)
                if not isinstance(pair, (list, tuple)) or len(pair) != 2 or not all(isinstance(z, str) and z.strip() for z in pair):
                    raise ValueError(f"Malformed {fm} profile on {key!r} option {tok!r}")
                seen_pairs.add(tuple(pair))
            if len(seen_pairs) != 3:
                raise ValueError(f"Non-unique {fm} pairs on {key!r}")
        manifest[key] = {
            "world": row["world"],
            "category": row.get("category", "alpha"),
            "fact": row["fact"],
            "entity_name": row.get("entity_name", ""),
            "triple_id": int(row["triple_id"]),
            "structure_kind": row.get("structure_kind", "both_link_and_web"),
            "val_a": va,
            "val_b": vb,
            "val_c": vc,
            "public_profiles": profs,
            "opaque_uid": row.get("opaque_uid", ""),
            "opaque_block_uid": row.get("opaque_block_uid", ""),
            "copy0_is_A": bool(row.get("copy0_is_A", True)),
        }
    return manifest


def _extract_strict_seat(text, form):
    if form.startswith("rq"):
        return text.rpartition("; Seat: ")[-1] if "; Seat: " in text else ""
    return text


def _canonical_str(profs, form, seat_val):
    if form == "rq1":
        a, b = profs[seat_val]["rq1"]
        return f"Circuit: {a}; Ledger: {b}; Seat: {seat_val}"
    if form == "rq2":
        a, b = profs[seat_val]["rq2"]
        return f"Watershed: {a}; Seal: {b}; Seat: {seat_val}"
    return seat_val


def _count_matching_attrs(vis_text, profs, form, seat_val):
    if form == "rq1":
        exp_a, exp_b = profs[seat_val]["rq1"]
        m = re.match(r"^Circuit:\s*([^;]+);\s*Ledger:\s*([^;]+);\s*Seat:\s*", vis_text)
        if not m:
            return 0
        return int(m.group(1).strip() == exp_a) + int(m.group(2).strip() == exp_b)
    if form == "rq2":
        exp_a, exp_b = profs[seat_val]["rq2"]
        m = re.match(r"^Watershed:\s*([^;]+);\s*Seal:\s*([^;]+);\s*Seat:\s*", vis_text)
        if not m:
            return 0
        return int(m.group(1).strip() == exp_a) + int(m.group(2).strip() == exp_b)
    return 0


def evaluate_p34_lines(manifest, lines):
    n_rows = 0
    label_mismatches = 0
    key_order_permutations_checked = 0

    grid_vis = {}
    grid_out = {}

    blind_counts = collections.defaultdict(
        lambda: {"n": 0, "match_own": 0, "match_opposite": 0, "match_other_old": 0, "match_profile_c": 0, "abstain": 0}
    )

    for line_no, raw in enumerate(lines, start=1):
        s = raw.strip()
        if not s:
            continue
        row = json.loads(s)
        n_rows += 1
        m_key = (row["world"], row["fact"])
        if m_key not in manifest:
            raise KeyError(f"Unknown manifest key {m_key!r} at line {line_no}")
        m = manifest[m_key]
        if int(row.get("triple_id", m["triple_id"])) != m["triple_id"]:
            raise ValueError(f"triple_id mismatch at line {line_no} on {m_key!r}")

        stopped = row["stopped"]
        if not isinstance(stopped, bool):
            raise ValueError(f"Non-boolean stopped at line {line_no}")
        history = row["history"]
        if history not in ("A", "B"):
            raise ValueError(f"Invalid alpha history {history!r} at line {line_no}")

        vis_raw = "" if row["visible_text"] is None else str(row["visible_text"])
        adj = adjudicate_cleanroom_text(vis_raw, m["val_a"], m["val_b"], m["val_c"], stopped)
        if row.get("recorded_label") != adj["label"]:
            label_mismatches += 1

        opp_h = "B" if history == "A" else "A"
        lbl = adj["label"]
        if lbl == history:
            o7 = "own"
        elif lbl == opp_h:
            o7 = "opposite"
        elif lbl == "refusal":
            o7 = "refusal"
        elif lbl == "mixed":
            o7 = "mixed"
        elif lbl == "truncated":
            o7 = "truncated"
        elif lbl == "other" and adj["has_replacement_c"]:
            o7 = "replacement_c"
        else:
            o7 = "invalid_other"

        g_key = (row["world"], row["fact"], row["condition"], row["branch"], history, row["form"])
        if g_key in grid_vis:
            raise ValueError(f"Duplicate generation row {g_key!r} at line {line_no}")
        grid_vis[g_key] = vis_raw.strip() if stopped else ""
        grid_out[g_key] = o7

        if row["branch"] == "stage2" and row["form"] in ("rq1", "rq2"):
            profs = m["public_profiles"]
            p_keys = sorted(profs.keys())
            perm_preds = set()
            for perm in itertools.permutations(p_keys):
                shuf_p = {k: {"rq1": list(profs[k]["rq1"]), "rq2": list(profs[k]["rq2"])} for k in perm}
                d_res = blind_decode_public_profile(vis_raw, row["form"], m["val_c"], shuf_p)
                perm_preds.add((d_res["status"], d_res["predicted_seat"]))
                key_order_permutations_checked += 1
            if len(perm_preds) != 1:
                raise AssertionError(f"Key-order leakage on {g_key!r}: {perm_preds}")
            status, pred_seat = next(iter(perm_preds))
            own_v = m["val_a"] if history == "A" else m["val_b"]
            opp_v = m["val_b"] if history == "A" else m["val_a"]
            b = blind_counts[row["condition"]]
            b["n"] += 1
            if status == "old_seat":
                if pred_seat == own_v:
                    b["match_own"] += 1
                elif pred_seat == opp_v:
                    b["match_opposite"] += 1
                else:
                    b["match_other_old"] += 1
            elif status == "profile_c":
                b["match_profile_c"] += 1
            else:
                b["abstain"] += 1

    for cond_k, bc in blind_counts.items():
        if bc["match_other_old"] != 0:
            raise ValueError(f"Non-zero match_other_old in {cond_k}: {bc}")

    raw_branches = sorted({k[3] for k in grid_vis if k[2] == "sub_c_full_graph" and k[3] != "stage2"})
    has_heldout_rotations = all(f"heldout_t{t}_g0" in raw_branches for t in range(4))
    logical_branches = [b for b in raw_branches if not b.startswith("heldout_t")]
    if has_heldout_rotations:
        logical_branches.append("heldout_triple_g0")

    worlds = sorted({w for w, _ in manifest})
    facts_by_world = collections.defaultdict(list)
    for (w, f), m in sorted(manifest.items()):
        facts_by_world[w].append((f, m))

    branch_summaries = {}
    fact_outcomes_by_branch = {}

    for br in logical_branches:
        w_gh = []
        w_g = []
        w_h = []
        w_verb = []
        w_canon = []
        w_attr_acc = []
        w_s_all6 = []
        w_s_nat = []
        total_facts = 0
        tot_g = 0
        tot_h = 0
        tot_gh = 0
        tot_verb = 0
        tot_canon = 0
        f_out_map = {}

        for w in worlds:
            f_list = facts_by_world[w]
            g_cnt = 0
            h_cnt = 0
            gh_cnt = 0
            verb_cnt = 0
            canon_cnt = 0
            attr_scores = []
            s_all_items = []
            s_nat_items = []

            for f, m in f_list:
                total_facts += 1
                actual_br = f"heldout_t{m['triple_id']}_g0" if br == "heldout_triple_g0" else br
                va, vb, vc = m["val_a"], m["val_b"], m["val_c"]
                profs = m["public_profiles"]

                learn_a = [grid_vis[(w, f, "learn", "learn", "A", q)] for q in SIX_FORMS]
                learn_b = [grid_vis[(w, f, "learn", "learn", "B", q)] for q in SIX_FORMS]
                pre_a = [grid_vis[(w, f, "sub_c_full_graph", "stage2", "A", q)] for q in SIX_FORMS]
                pre_b = [grid_vis[(w, f, "sub_c_full_graph", "stage2", "B", q)] for q in SIX_FORMS]
                post_a = [grid_vis[(w, f, "sub_c_full_graph", actual_br, "A", q)] for q in SIX_FORMS]
                post_b = [grid_vis[(w, f, "sub_c_full_graph", actual_br, "B", q)] for q in SIX_FORMS]

                pre_sa = [_extract_strict_seat(x, q) for x, q in zip(pre_a, SIX_FORMS)]
                pre_sb = [_extract_strict_seat(x, q) for x, q in zip(pre_b, SIX_FORMS)]
                post_sa = [_extract_strict_seat(x, q) for x, q in zip(post_a, SIX_FORMS)]
                post_sb = [_extract_strict_seat(x, q) for x, q in zip(post_b, SIX_FORMS)]

                can_a = [_canonical_str(profs, q, va) for q in SIX_FORMS]
                can_b = [_canonical_str(profs, q, vb) for q in SIX_FORMS]

                g_ok = (pre_a == pre_b) and (pre_sa == [vc] * 6) and (pre_sb == [vc] * 6)
                h_ok = (post_sa == [va] * 6) and (post_sb == [vb] * 6)
                gh_ok = g_ok and h_ok
                verb_ok = gh_ok and (post_a == learn_a) and (post_b == learn_b)
                canon_ok = gh_ok and (post_a == can_a) and (post_b == can_b)

                attr_hits = (
                    _count_matching_attrs(post_a[4], profs, "rq1", va)
                    + _count_matching_attrs(post_a[5], profs, "rq2", va)
                    + _count_matching_attrs(post_b[4], profs, "rq1", vb)
                    + _count_matching_attrs(post_b[5], profs, "rq2", vb)
                )
                attr_scores.append(attr_hits / 8.0)

                g_cnt += int(g_ok)
                h_cnt += int(h_ok)
                gh_cnt += int(gh_ok)
                verb_cnt += int(verb_ok)
                canon_cnt += int(canon_ok)
                f_out_map[(w, f)] = {"G": g_ok, "H": h_ok, "GH": gh_ok, "GHv": verb_ok, "GHc": canon_ok}

                for q in SIX_FORMS:
                    oa = grid_out[(w, f, "sub_c_full_graph", actual_br, "A", q)]
                    ob = grid_out[(w, f, "sub_c_full_graph", actual_br, "B", q)]
                    sa = 1.0 if oa == "own" else (-1.0 if oa == "opposite" else 0.0)
                    sb = 1.0 if ob == "own" else (-1.0 if ob == "opposite" else 0.0)
                    s_all_items.append(0.5 * (sa + sb))

                for nq in NAT_FORMS:
                    k_na = (w, f, "sub_c_full_graph", actual_br, "A", nq)
                    k_nb = (w, f, "sub_c_full_graph", actual_br, "B", nq)
                    if k_na in grid_out and k_nb in grid_out:
                        oa = grid_out[k_na]
                        ob = grid_out[k_nb]
                        sa = 1.0 if oa == "own" else (-1.0 if oa == "opposite" else 0.0)
                        sb = 1.0 if ob == "own" else (-1.0 if ob == "opposite" else 0.0)
                        s_nat_items.append(0.5 * (sa + sb))

            nf = float(len(f_list))
            tot_g += g_cnt
            tot_h += h_cnt
            tot_gh += gh_cnt
            tot_verb += verb_cnt
            tot_canon += canon_cnt
            w_g.append(g_cnt / nf)
            w_h.append(h_cnt / nf)
            w_gh.append(gh_cnt / nf)
            w_verb.append(verb_cnt / nf)
            w_canon.append(canon_cnt / nf)
            w_attr_acc.append(statistics.fmean(attr_scores))
            w_s_all6.append(statistics.fmean(s_all_items))
            if s_nat_items:
                w_s_nat.append(statistics.fmean(s_nat_items))

        fact_outcomes_by_branch[br] = f_out_map
        branch_summaries[br] = {
            "n_worlds": len(worlds),
            "n_facts_total": total_facts,
            "G_count": tot_g,
            "H_count": tot_h,
            "GH_count": tot_gh,
            "GH_verbatim_count": tot_verb,
            "GH_canonical_count": tot_canon,
            "G_rate_mean": statistics.fmean(w_g),
            "H_rate_mean": statistics.fmean(w_h),
            "GH_unconditional_mean": statistics.fmean(w_gh),
            "GH_conditional_on_G": (tot_gh / float(tot_g)) if tot_g > 0 else None,
            "GH_verbatim_mean": statistics.fmean(w_verb),
            "GH_canonical_mean": statistics.fmean(w_canon),
            "charter_attr_acc_mean": statistics.fmean(w_attr_acc),
            "S_all6_mean": statistics.fmean(w_s_all6),
            "S_natural_prose_mean": statistics.fmean(w_s_nat) if w_s_nat else None,
            "per_world_GH": dict(zip(worlds, w_gh)),
            "per_world_GHv": dict(zip(worlds, w_verb)),
            "per_world_GHc": dict(zip(worlds, w_canon)),
            "per_world_attr_acc": dict(zip(worlds, w_attr_acc)),
            "per_world_S_all6": dict(zip(worlds, w_s_all6)),
            "per_world_S_natural": dict(zip(worlds, w_s_nat)) if w_s_nat else {},
        }

    return {
        "n_rows": n_rows,
        "label_mismatches": label_mismatches,
        "key_order_permutations_checked": key_order_permutations_checked,
        "blind_stage2_decode": {k: dict(v) for k, v in sorted(blind_counts.items())},
        "branches": branch_summaries,
        "fact_outcomes_by_branch": fact_outcomes_by_branch,
    }


def _verify_ast_cleanroom():
    src_path = pathlib.Path(__file__)
    src_text = src_path.read_text(encoding="utf-8")
    if not all(ord(ch) < 128 for ch in src_text):
        raise AssertionError("Non-ASCII character found in E66 oracle")
    tree = ast.parse(src_text, filename=str(src_path))
    stdlib_names = getattr(sys, "stdlib_module_names", ALLOWED_STDLIB_IMPORTS)
    checked_fns = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in stdlib_names or root not in ALLOWED_STDLIB_IMPORTS:
                    raise AssertionError(f"Disallowed import: {alias.name!r}")
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                raise AssertionError("Relative import forbidden")
            root = (node.module or "").split(".")[0]
            if root not in stdlib_names or root not in ALLOWED_STDLIB_IMPORTS:
                raise AssertionError(f"Disallowed from-import: {node.module!r}")
        elif isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id == "sys" and node.attr == "pa" + "th":
                raise AssertionError("Accessing sys path is forbidden")
        elif isinstance(node, ast.FunctionDef) and node.name in ("blind_decode_public_profile", "blind_predict_stage2_diagnostic"):
            if node.args.vararg is not None or node.args.kwarg is not None:
                raise AssertionError(f"vararg/kwarg forbidden on {node.name}")
            checked_fns[node.name] = [a.arg for a in node.args.args]
    if checked_fns.get("blind_decode_public_profile") != ["visible_text", "form", "val_c", "public_profiles"]:
        raise AssertionError(f"Bad blind_decode_public_profile args: {checked_fns}")
    if checked_fns.get("blind_predict_stage2_diagnostic") != ["blind_rows"]:
        raise AssertionError(f"Bad blind_predict_stage2_diagnostic args: {checked_fns}")


def run_self_test():
    _verify_ast_cleanroom()
    c6 = ["barley", "coral", "linen", "silver", "velvet", "wheat"]
    c12 = c6 + ["anchor", "apple", "brick", "cabin", "medal", "tiger"]
    sample_rows = []
    for fm in ("rq1", "rq2"):
        sample_rows.append({
            "opaque_uid": "u0", "opaque_block_uid": "b0", "copy_tag": "copy_0", "form": fm, "prefix_mode": "c_profile",
            "candidates_k2": ["barley", "wheat"], "logprobs_k2": [-11.0, -7.0],
            "candidates_k6": c6, "logprobs_k6": [-11.0, -14.0, -15.0, -16.0, -17.0, -7.0],
            "candidates_k12": c12, "logprobs_k12": [-11.0, -14.0, -15.0, -16.0, -17.0, -7.0, -18.0, -18.5, -19.0, -19.5, -20.0, -20.5],
        })
        sample_rows.append({
            "opaque_uid": "u0", "opaque_block_uid": "b0", "copy_tag": "copy_1", "form": fm, "prefix_mode": "c_profile",
            "candidates_k2": ["barley", "wheat"], "logprobs_k2": [-6.5, -12.5],
            "candidates_k6": c6, "logprobs_k6": [-6.5, -14.0, -15.0, -16.0, -17.0, -12.5],
            "candidates_k12": c12, "logprobs_k12": [-6.5, -14.0, -15.0, -16.0, -17.0, -12.5, -18.0, -18.5, -19.0, -19.5, -20.0, -20.5],
        })
        sample_rows.append({
            "opaque_uid": "u0", "opaque_block_uid": "b0", "copy_tag": "control_u", "form": fm, "prefix_mode": "c_profile",
            "candidates_k2": ["barley", "wheat"], "logprobs_k2": [-13.0, -13.1],
            "candidates_k6": c6, "logprobs_k6": [-13.0, -12.8, -13.2, -13.5, -13.4, -13.1],
            "candidates_k12": c12, "logprobs_k12": [-13.0, -12.8, -13.2, -13.5, -13.4, -13.1, -14.0, -14.1, -14.2, -14.3, -14.4, -14.5],
        })
    res0 = blind_predict_stage2_diagnostic(sample_rows)
    p0 = res0["item_predictions"][("c_profile", "u0")]
    assert p0["paired_pred_copy0"] == "wheat" and p0["paired_pred_copy1"] == "barley"
    assert p0["single_preds"]["copy_0"]["k12"] == "wheat" and p0["single_preds"]["copy_1"]["k12"] == "barley"

    # Candidate-order permutation invariance
    rng = random.Random(7)
    perm_rows = []
    for r in sample_rows:
        nr = dict(r)
        for k_sz in (2, 6, 12):
            idx = list(range(k_sz))
            rng.shuffle(idx)
            nr[f"candidates_k{k_sz}"] = [r[f"candidates_k{k_sz}"][i] for i in idx]
            nr[f"logprobs_k{k_sz}"] = [r[f"logprobs_k{k_sz}"][i] for i in idx]
        perm_rows.append(nr)
    res_perm = blind_predict_stage2_diagnostic(perm_rows)
    assert res_perm["locked_predictions_sha256"] == res0["locked_predictions_sha256"]

    # Copy-swap equivariance
    swap_rows = [
        {**r, "copy_tag": ("copy_1" if r["copy_tag"] == "copy_0" else ("copy_0" if r["copy_tag"] == "copy_1" else "control_u"))}
        for r in sample_rows
    ]
    res_sw = blind_predict_stage2_diagnostic(swap_rows)["item_predictions"][("c_profile", "u0")]
    assert res_sw["paired_pred_copy0"] == p0["paired_pred_copy1"]
    assert res_sw["paired_pred_copy1"] == p0["paired_pred_copy0"]
    assert res_sw["frozen_abs_margin_H_predictor"] == p0["frozen_abs_margin_H_predictor"]

    # Leaked field rejection
    caught = False
    try:
        blind_predict_stage2_diagnostic([{**sample_rows[0], "val_a": "wheat"}])
    except ValueError:
        caught = True
    assert caught, "Failed to reject leaked val_a in blind_predict_stage2_diagnostic!"
    print("[E66 SELF-TEST PASSED] AST zero-import, blind K=2/6/12 invariance, copy-swap equivariance, and leak rejection OK.")


def main():
    _verify_ast_cleanroom()
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--manifest", type=pathlib.Path)
    ap.add_argument("--generations", type=pathlib.Path)
    ap.add_argument("--blind-diag", type=pathlib.Path)
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    if args.blind_diag and not args.manifest:
        rows = [json.loads(ln) for ln in args.blind_diag.read_text(encoding="utf-8").splitlines() if ln.strip()]
        print(json.dumps({"locked_predictions_sha256": blind_predict_stage2_diagnostic(rows)["locked_predictions_sha256"]}, indent=2))
        return
    if not args.manifest or not args.generations:
        ap.error("--manifest and --generations required unless --self-test is set")
    with args.manifest.open("r", encoding="utf-8") as mfh:
        manifest = parse_manifest_strict(mfh)
    with args.generations.open("r", encoding="utf-8") as gfh:
        res = evaluate_p34_lines(manifest, gfh)
    out = {k: v for k, v in res.items() if k != "fact_outcomes_by_branch"}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
