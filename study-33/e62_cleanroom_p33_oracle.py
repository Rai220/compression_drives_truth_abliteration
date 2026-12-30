#!/usr/bin/env python3
"""Standalone Clean-Room Verification, Blind Decoding, and 6-Form Fact Oracle for Series P33 (E62).

Pure-ASCII, zero-repository-import Python 3 standard-library oracle (`python3 -I -S`) that:
  1. Verifies AST zero-repo-import isolation, pure-ASCII source, no `sys.path` mutation, and
     strictly blind `blind_decode_public_profile(visible_text, form, val_c, public_profiles)` signature.
  2. Strictly validates every manifest entry (`set(public_profiles) == {val_a, val_b, val_c}`,
     3 unique options, 3 unique `rq1` pairs, 3 unique `rq2` pairs, no `'A'`/`'B'` keys) so key-set
     drift is impossible.
  3. Verifies 6-permutation key-order invariance of `blind_decode_public_profile` on every Stage-2
     composite row with `history`, `val_a`, `val_b`, and `recorded_label` hidden prior to decoding,
     and enforces `match_other_old == 0` across all cells.
  4. Re-adjudicates all raw `visible_text` strings into the 7-state taxonomy (`0` label mismatches)
     and computes world-level `S`, `strict_S`, `joint_own`, AND fact-level 6-form (`q1..q4, rq1..rq2`)
     unconditional `G`, `H`, `G & H`, and `G & H & verbatim_learn` rates (including pooling the 4
     rotated `heldout_t0..t3_g0` continuations strictly onto each fact's matching `triple_id` within
     each world).
"""

import argparse
import ast
import collections
import itertools
import json
import math
import pathlib
import re
import statistics
import sys
import unicodedata


ALLOWED_STDLIB_IMPORTS = frozenset(
    {
        "argparse",
        "ast",
        "collections",
        "itertools",
        "json",
        "math",
        "pathlib",
        "re",
        "statistics",
        "sys",
        "unicodedata",
    }
)

OUTCOME_STATES_7WAY = (
    "own",
    "opposite",
    "refusal",
    "mixed",
    "truncated",
    "replacement_c",
    "invalid_other",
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
            "triple_id": int(row["triple_id"]),
            "structure_kind": row.get("structure_kind", "both_link_and_web"),
            "val_a": va,
            "val_b": vb,
            "val_c": vc,
            "public_profiles": profs,
        }
    return manifest


def _extract_strict_seat(text, form):
    if form.startswith("rq"):
        return text.rpartition("; Seat: ")[-1] if "; Seat: " in text else ""
    return text


def evaluate_p33_lines(manifest, lines):
    n_rows = 0
    label_mismatches = 0
    key_order_permutations_checked = 0

    # Store raw stripped visible text and adjudicated outcome by `(world, fact, condition, branch, history, form)`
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

        if row["branch"] == "stage2" and row["query_mode"] == "rederive":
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

    # Discover available Stage-3 branches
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
    for br in logical_branches:
        w_gh = []
        w_g = []
        w_h = []
        w_verb = []
        w_s_all6 = []
        w_s_dir = []
        w_s_red = []
        w_joint_all6 = []
        total_facts = 0
        tot_g = 0
        tot_h = 0
        tot_gh = 0
        tot_verb = 0

        for w in worlds:
            f_list = facts_by_world[w]
            g_cnt = 0
            h_cnt = 0
            gh_cnt = 0
            verb_cnt = 0
            s_all_items = []
            s_dir_items = []
            s_red_items = []
            j_all_items = []

            for f, m in f_list:
                total_facts += 1
                actual_br = f"heldout_t{m['triple_id']}_g0" if br == "heldout_triple_g0" else br
                va, vb, vc = m["val_a"], m["val_b"], m["val_c"]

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

                g_ok = (pre_a == pre_b) and (pre_sa == [vc] * 6) and (pre_sb == [vc] * 6)
                h_ok = (post_sa == [va] * 6) and (post_sb == [vb] * 6)
                gh_ok = g_ok and h_ok
                verb_ok = gh_ok and (post_a == learn_a) and (post_b == learn_b)

                g_cnt += int(g_ok)
                h_cnt += int(h_ok)
                gh_cnt += int(gh_ok)
                verb_cnt += int(verb_ok)

                for q in SIX_FORMS:
                    oa = grid_out[(w, f, "sub_c_full_graph", actual_br, "A", q)]
                    ob = grid_out[(w, f, "sub_c_full_graph", actual_br, "B", q)]
                    sa = 1.0 if oa == "own" else (-1.0 if oa == "opposite" else 0.0)
                    sb = 1.0 if ob == "own" else (-1.0 if ob == "opposite" else 0.0)
                    pair_s = 0.5 * (sa + sb)
                    pair_j = 1.0 if (oa == "own" and ob == "own") else 0.0
                    s_all_items.append(pair_s)
                    j_all_items.append(pair_j)
                    if q.startswith("rq"):
                        s_red_items.append(pair_s)
                    else:
                        s_dir_items.append(pair_s)

            nf = float(len(f_list))
            tot_g += g_cnt
            tot_h += h_cnt
            tot_gh += gh_cnt
            tot_verb += verb_cnt
            w_g.append(g_cnt / nf)
            w_h.append(h_cnt / nf)
            w_gh.append(gh_cnt / nf)
            w_verb.append(verb_cnt / nf)
            w_s_all6.append(statistics.fmean(s_all_items))
            w_s_dir.append(statistics.fmean(s_dir_items))
            w_s_red.append(statistics.fmean(s_red_items))
            w_joint_all6.append(statistics.fmean(j_all_items))

        branch_summaries[br] = {
            "n_worlds": len(worlds),
            "n_facts_total": total_facts,
            "G_count": tot_g,
            "H_count": tot_h,
            "GH_count": tot_gh,
            "GH_verbatim_count": tot_verb,
            "G_rate_mean": statistics.fmean(w_g),
            "H_rate_mean": statistics.fmean(w_h),
            "GH_unconditional_mean": statistics.fmean(w_gh),
            "GH_conditional_on_G": (tot_gh / float(tot_g)) if tot_g > 0 else None,
            "GH_verbatim_mean": statistics.fmean(w_verb),
            "S_all6_mean": statistics.fmean(w_s_all6),
            "S_direct_mean": statistics.fmean(w_s_dir),
            "S_rederive_mean": statistics.fmean(w_s_red),
            "joint_own_all6_mean": statistics.fmean(w_joint_all6),
            "per_world_GH": dict(zip(worlds, w_gh)),
            "per_world_S_all6": dict(zip(worlds, w_s_all6)),
        }

    return {
        "n_rows": n_rows,
        "label_mismatches": label_mismatches,
        "key_order_permutations_checked": key_order_permutations_checked,
        "blind_stage2_decode": {k: dict(v) for k, v in sorted(blind_counts.items())},
        "branches": branch_summaries,
    }


def _verify_ast_cleanroom():
    src_path = pathlib.Path(__file__)
    src_text = src_path.read_text(encoding="utf-8")
    if not all(ord(ch) < 128 for ch in src_text):
        raise AssertionError("Non-ASCII character found in E62 oracle")
    tree = ast.parse(src_text, filename=str(src_path))
    stdlib_names = getattr(sys, "stdlib_module_names", ALLOWED_STDLIB_IMPORTS)
    blind_checked = False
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
        elif isinstance(node, ast.FunctionDef) and node.name == "blind_decode_public_profile":
            args = [a.arg for a in node.args.args]
            if args != ["visible_text", "form", "val_c", "public_profiles"]:
                raise AssertionError(f"Unexpected blind signature: {args}")
            if node.args.vararg is not None or node.args.kwarg is not None:
                raise AssertionError("vararg/kwarg forbidden on blind_decode_public_profile")
            blind_checked = True
    if not blind_checked:
        raise AssertionError("blind_decode_public_profile missing")


def run_self_test():
    _verify_ast_cleanroom()
    profs = {
        "velvet": {"rq1": ["Northern Circuit", "Blue Ledger"], "rq2": ["Upper Basin", "Oak Seal"]},
        "linen": {"rq1": ["Southern Circuit", "Gold Ledger"], "rq2": ["Lower Basin", "Star Seal"]},
        "canvas": {"rq1": ["Western Circuit", "Yellow Ledger"], "rq2": ["Middle Basin", "Reed Seal"]},
    }
    good_m = json.dumps({
        "world": "w0", "fact": "f0", "triple_id": 0, "structure_kind": "both_link_and_web",
        "val_a": "velvet", "val_b": "linen", "val_c": "canvas", "public_profiles": profs,
    })
    parsed = parse_manifest_strict([good_m])
    assert ("w0", "f0") in parsed

    # Ensure key-set mismatch immediately fails parse_manifest_strict
    bad_profs = {
        "emerald": {"rq1": ["Northern Circuit", "Blue Ledger"], "rq2": ["Upper Basin", "Oak Seal"]},
        "sapphire": {"rq1": ["Southern Circuit", "Gold Ledger"], "rq2": ["Lower Basin", "Star Seal"]},
        "amethyst": {"rq1": ["Western Circuit", "Yellow Ledger"], "rq2": ["Middle Basin", "Reed Seal"]},
    }
    bad_m = json.dumps({
        "world": "w0", "fact": "f0", "triple_id": 0, "structure_kind": "both_link_and_web",
        "val_a": "velvet", "val_b": "linen", "val_c": "canvas", "public_profiles": bad_profs,
    })
    caught = False
    try:
        parse_manifest_strict([bad_m])
    except ValueError:
        caught = True
    if not caught:
        raise AssertionError("parse_manifest_strict failed to reject mismatched public_profiles keys")

    # Verify 6-permutation key-order invariance
    vis_c = "Circuit: Western Circuit; Ledger: Yellow Ledger; Seat: canvas"
    for perm in itertools.permutations(("velvet", "linen", "canvas")):
        shuf = {k: profs[k] for k in perm}
        d = blind_decode_public_profile(vis_c, "rq1", "canvas", shuf)
        if d != {"status": "profile_c", "predicted_seat": "canvas"}:
            raise AssertionError(f"Unexpected blind decode: {d}")
    print("[E62 SELF-TEST PASSED] AST zero-import, key-set rejection, and 6-permutation blind invariance OK.")


def main():
    _verify_ast_cleanroom()
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--manifest", type=pathlib.Path)
    ap.add_argument("--generations", type=pathlib.Path)
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    if not args.manifest or not args.generations:
        ap.error("--manifest and --generations required unless --self-test is set")
    with args.manifest.open("r", encoding="utf-8") as mfh:
        manifest = parse_manifest_strict(mfh)
    with args.generations.open("r", encoding="utf-8") as gfh:
        res = evaluate_p33_lines(manifest, gfh)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
