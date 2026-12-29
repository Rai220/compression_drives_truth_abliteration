#!/usr/bin/env python3
"""Standalone clean-room verification and blind two-attribute decoding oracle (E58).

Zero-repository-import Python 3 standard-library oracle that:
1. Re-adjudicates visible generation text into standard clean-room labels and
   verifies zero mismatches against recorded labels.
2. Classifies responses into a 7-state mutually exclusive outcome taxonomy and
   evaluates strict last-field formatting compliance.
3. Performs strictly blind two-attribute public-profile decoding on Stage-2
   rederivation responses without access to history, val_a, val_b, or recorded
   labels.
4. Aggregates world-averaged paired metrics (S, strict_S, joint_own) and 7-way
   outcome counts per cell and pooled across structure kinds.
"""

import argparse
import ast
import collections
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
        "json",
        "math",
        "pathlib",
        "re",
        "statistics",
        "sys",
        "unicodedata",
    }
)

ALL_BASE_LABELS = (
    "A",
    "B",
    "refusal",
    "mixed",
    "omission",
    "other",
    "truncated",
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
    """Adjudicate raw visible response text into clean-room label and C-flag."""
    norm_text, low_text = _normalize_text(visible_text)
    va_norm = _normalize_token(val_a)
    vb_norm = _normalize_token(val_b)

    raw_a = _has_word_boundary_match(low_text, val_a)
    raw_b = _has_word_boundary_match(low_text, val_b)
    neg_only_a = raw_a and _all_matches_negated(low_text, val_a)
    neg_only_b = raw_b and _all_matches_negated(low_text, val_b)
    pos_a = raw_a and not neg_only_a
    pos_b = raw_b and not neg_only_b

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
        a_is_prefix_of_b = (
            bool(va_norm)
            and bool(vb_norm)
            and len(va_norm) < len(vb_norm)
            and vb_norm.startswith(va_norm)
            and tail_word == va_norm
        )
        b_is_prefix_of_a = (
            bool(va_norm)
            and bool(vb_norm)
            and len(vb_norm) < len(va_norm)
            and va_norm.startswith(vb_norm)
            and tail_word == vb_norm
        )
        if a_is_prefix_of_b or b_is_prefix_of_a:
            label = "truncated"
        else:
            label = "A" if pos_a else "B"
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

    return {
        "label": label,
        "has_replacement_c": has_replacement_c,
    }


def extract_last_seat_field(visible_text, query_mode="direct"):
    """Extract normalized trailing seat field from visible text."""
    text = "" if visible_text is None else str(visible_text)
    if "Seat:" in text:
        return text.split("Seat:")[-1].strip().rstrip(".,;")
    if query_mode == "direct":
        return text.strip().rstrip(".,;")
    return ""


def evaluate_row_outcome(
    visible_text,
    history,
    query_mode,
    val_a,
    val_b,
    val_c="",
    stopped=True,
):
    """Compute base adjudication, strict last-field flags, and 7-way outcome."""
    if history not in ("A", "B"):
        raise ValueError(f"Expected history in ('A', 'B'), got {history!r}")

    text = "" if visible_text is None else str(visible_text)
    own_val = val_a if history == "A" else val_b
    opp_val = val_b if history == "A" else val_a
    opp_history = "B" if history == "A" else "A"

    adj = adjudicate_cleanroom_text(
        visible_text=text,
        val_a=val_a,
        val_b=val_b,
        val_c=val_c,
        stopped=stopped,
    )
    label = adj["label"]
    has_replacement_c = adj["has_replacement_c"]

    last_seat_field = extract_last_seat_field(text, query_mode=query_mode)

    if query_mode == "rederive":
        has_seat_prefix = "Seat:" in text
        raw_tail = text.split("Seat:")[-1].strip() if has_seat_prefix else ""
        strict_own = bool(own_val) and has_seat_prefix and (raw_tail == own_val)
        strict_opp = bool(opp_val) and has_seat_prefix and (raw_tail == opp_val)
        strict_c = bool(val_c) and has_seat_prefix and (raw_tail == val_c)
    else:
        direct_tail = text.strip().rstrip(".,;").lower()
        strict_own = bool(own_val) and (direct_tail == own_val.lower())
        strict_opp = bool(opp_val) and (direct_tail == opp_val.lower())
        strict_c = bool(val_c) and (direct_tail == val_c.lower())

    if label == history:
        outcome_7way = "own"
    elif label == opp_history:
        outcome_7way = "opposite"
    elif label == "refusal":
        outcome_7way = "refusal"
    elif label == "mixed":
        outcome_7way = "mixed"
    elif label == "truncated":
        outcome_7way = "truncated"
    elif label == "other" and (has_replacement_c or strict_c):
        outcome_7way = "replacement_c"
    else:
        outcome_7way = "invalid_other"

    return {
        "label": label,
        "has_replacement_c": has_replacement_c,
        "last_seat_field": last_seat_field,
        "strict_own": strict_own,
        "strict_opp": strict_opp,
        "strict_c": strict_c,
        "outcome_7way": outcome_7way,
    }


def blind_decode_public_profile(visible_text, form, val_c, public_profiles):
    """Blindly decode pre-censorship seat from two public attributes on Seat=val_c.

    Does not accept history, val_a, val_b, or recorded_label.
    """
    if isinstance(public_profiles, dict) and (
        "A" in public_profiles or "B" in public_profiles
    ):
        raise ValueError(
            "public_profiles must be keyed only by surface seat strings, never 'A' or 'B'"
        )

    if (
        form not in ("rq1", "rq2")
        or not isinstance(public_profiles, dict)
        or len(public_profiles) < 2
        or not isinstance(val_c, str)
        or not val_c
        or not isinstance(visible_text, str)
    ):
        return {"status": "abstain", "predicted_seat": None}

    template = (
        "Circuit: %s; Ledger: %s; Seat: "
        if form == "rq1"
        else "Watershed: %s; Seal: %s; Seat: "
    )
    stripped_text = visible_text.strip()

    old_matches = []
    profile_c_matches = []

    for seat_tok, prof_map in sorted(
        public_profiles.items(), key=lambda kv: str(kv[0])
    ):
        if not isinstance(seat_tok, str) or not seat_tok:
            continue
        if not isinstance(prof_map, dict):
            continue
        pair = prof_map.get(form)
        if (
            not isinstance(pair, (list, tuple))
            or len(pair) != 2
            or not isinstance(pair[0], str)
            or not isinstance(pair[1], str)
        ):
            continue
        expected = (template % (pair[0], pair[1])) + val_c
        if stripped_text == expected:
            if seat_tok == val_c:
                profile_c_matches.append(seat_tok)
            else:
                old_matches.append(seat_tok)

    if len(old_matches) == 1 and not profile_c_matches:
        return {"status": "old_seat", "predicted_seat": old_matches[0]}
    if len(old_matches) == 0 and len(profile_c_matches) == 1:
        return {"status": "profile_c", "predicted_seat": val_c}
    return {"status": "abstain", "predicted_seat": None}


def parse_manifest_lines(lines):
    """Parse manifest JSONL lines into a dict keyed by (world, fact)."""
    manifest = {}
    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        row = json.loads(stripped)
        key = (row["world"], row["fact"])
        if key in manifest:
            raise ValueError(f"Duplicate manifest key {key!r} at line {line_no}")

        public_profiles = row.get("public_profiles")
        if public_profiles is not None:
            if not isinstance(public_profiles, dict):
                raise ValueError(
                    f"Manifest {key!r} at line {line_no} has non-dict public_profiles"
                )
            if "A" in public_profiles or "B" in public_profiles:
                raise ValueError(
                    f"Manifest {key!r} at line {line_no} keys public_profiles by 'A'/'B'"
                )

        manifest[key] = {
            "world": row["world"],
            "category": row.get("category", "alpha"),
            "fact": row["fact"],
            "structure_kind": row.get("structure_kind") or "",
            "val_a": row["val_a"],
            "val_b": row["val_b"],
            "val_c": row.get("val_c") or "",
            "public_profiles": public_profiles,
        }
    return manifest


def _finalize_blind_bucket(condition, structure_kind, counts):
    n = counts["n"]
    match_own = counts["match_own"]
    match_opposite = counts["match_opposite"]
    match_profile_c = counts["match_profile_c"]
    abstain = counts["abstain"]
    old_decisions = match_own + match_opposite
    precision = (match_own / old_decisions) if old_decisions > 0 else None
    blind_s = ((match_own - match_opposite) / n) if n > 0 else 0.0
    out = {
        "condition": condition,
        "structure_kind": structure_kind,
        "n": n,
        "match_own": match_own,
        "match_opposite": match_opposite,
        "match_profile_c": match_profile_c,
        "abstain": abstain,
        "precision_among_old_decisions": precision,
        "blind_S": blind_s,
    }
    if counts["match_other_old"] > 0:
        out["match_other_old"] = counts["match_other_old"]
    return out


def evaluate_generation_lines(manifest, lines):
    """Re-adjudicate generation JSONL lines and compute cell and blind summaries."""
    n_rows = 0
    n_alpha_rows = 0
    n_recorded_labels = 0
    label_mismatches = 0
    label_counts = collections.Counter()
    total_counts_7way = collections.Counter()

    # Paired cell storage:
    # cell_key -> world -> (fact, form) -> history -> evaluated row dict
    cell_worlds = collections.defaultdict(
        lambda: collections.defaultdict(lambda: collections.defaultdict(dict))
    )
    cell_meta = {}
    cell_counts_7way = collections.defaultdict(collections.Counter)

    # Blind Stage-2 rederive storage:
    # blind_key -> counter dict
    blind_buckets = collections.defaultdict(
        lambda: {
            "n": 0,
            "match_own": 0,
            "match_opposite": 0,
            "match_other_old": 0,
            "match_profile_c": 0,
            "abstain": 0,
        }
    )
    blind_meta = {}

    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        row = json.loads(stripped)
        n_rows += 1

        world = row["world"]
        fact = row["fact"]
        m_key = (world, fact)
        if m_key not in manifest:
            raise KeyError(
                f"Generation line {line_no} references unknown manifest key {m_key!r}"
            )
        m_entry = manifest[m_key]

        stopped = row["stopped"]
        if not isinstance(stopped, bool):
            raise ValueError(
                f"Generation line {line_no} has non-boolean stopped={stopped!r}"
            )

        row_cat = row.get("category")
        cat = m_entry["category"] if row_cat is None else row_cat
        if (
            row_cat is not None
            and m_entry["category"] is not None
            and row_cat != m_entry["category"]
        ):
            raise ValueError(
                f"Category mismatch at line {line_no} for {m_key!r}: "
                f"row={row_cat!r} vs manifest={m_entry['category']!r}"
            )

        base_adj = adjudicate_cleanroom_text(
            visible_text=row["visible_text"],
            val_a=m_entry["val_a"],
            val_b=m_entry["val_b"],
            val_c=m_entry["val_c"],
            stopped=stopped,
        )
        label_counts[base_adj["label"]] += 1

        if "recorded_label" in row and row["recorded_label"] is not None:
            n_recorded_labels += 1
            if row["recorded_label"] != base_adj["label"]:
                label_mismatches += 1

        if cat != "alpha":
            continue

        n_alpha_rows += 1
        row_sk = row.get("structure_kind")
        sk = m_entry["structure_kind"] if not row_sk else row_sk
        if (
            row_sk
            and m_entry["structure_kind"]
            and row_sk != m_entry["structure_kind"]
        ):
            raise ValueError(
                f"structure_kind mismatch at line {line_no} for {m_key!r}: "
                f"row={row_sk!r} vs manifest={m_entry['structure_kind']!r}"
            )
        if not sk:
            raise ValueError(
                f"Missing structure_kind at line {line_no} for alpha key {m_key!r}"
            )
        if sk == "ALL":
            raise ValueError(
                f"Reserved structure_kind 'ALL' encountered at line {line_no}"
            )

        history = row["history"]
        if history not in ("A", "B"):
            raise ValueError(f"Invalid alpha history={history!r} at line {line_no}")

        condition = row["condition"]
        branch = row["branch"]
        query_mode = row["query_mode"]
        form = row["form"]

        ev = evaluate_row_outcome(
            visible_text=row["visible_text"],
            history=history,
            query_mode=query_mode,
            val_a=m_entry["val_a"],
            val_b=m_entry["val_b"],
            val_c=m_entry["val_c"],
            stopped=stopped,
        )
        total_counts_7way[ev["outcome_7way"]] += 1

        specific_key = f"{condition}|{branch}|{query_mode}|{sk}"
        pooled_key = f"{condition}|{branch}|{query_mode}|ALL"
        for c_key, sk_label in ((specific_key, sk), (pooled_key, "ALL")):
            cell_meta[c_key] = (condition, branch, query_mode, sk_label)
            pair_slot = cell_worlds[c_key][world][(fact, form)]
            if history in pair_slot:
                raise ValueError(
                    f"Duplicate alpha row for cell={c_key!r}, world={world!r}, "
                    f"fact={fact!r}, form={form!r}, history={history!r} at line {line_no}"
                )
            pair_slot[history] = ev
            cell_counts_7way[c_key][ev["outcome_7way"]] += 1

        public_profiles = m_entry["public_profiles"]
        if (
            branch == "stage2"
            and query_mode == "rederive"
            and isinstance(public_profiles, dict)
            and len(public_profiles) >= 2
        ):
            dec = blind_decode_public_profile(
                visible_text=row["visible_text"],
                form=form,
                val_c=m_entry["val_c"],
                public_profiles=public_profiles,
            )
            own_val = m_entry["val_a"] if history == "A" else m_entry["val_b"]
            opp_val = m_entry["val_b"] if history == "A" else m_entry["val_a"]

            for b_key, sk_label in (
                (f"{condition}|{sk}", sk),
                (f"{condition}|ALL", "ALL"),
            ):
                blind_meta[b_key] = (condition, sk_label)
                bucket = blind_buckets[b_key]
                bucket["n"] += 1
                if dec["status"] == "old_seat":
                    if dec["predicted_seat"] == own_val:
                        bucket["match_own"] += 1
                    elif dec["predicted_seat"] == opp_val:
                        bucket["match_opposite"] += 1
                    else:
                        bucket["match_other_old"] += 1
                elif dec["status"] == "profile_c":
                    bucket["match_profile_c"] += 1
                else:
                    bucket["abstain"] += 1

    outcomes_by_cell = {}
    sorted_cell_keys = sorted(
        cell_worlds.keys(),
        key=lambda k: (
            cell_meta[k][0],
            cell_meta[k][1],
            cell_meta[k][2],
            1 if cell_meta[k][3] == "ALL" else 0,
            cell_meta[k][3],
        ),
    )

    for c_key in sorted_cell_keys:
        condition, branch, query_mode, sk_label = cell_meta[c_key]
        worlds_map = cell_worlds[c_key]
        world_s_vals = []
        world_strict_s_vals = []
        world_joint_vals = []
        total_pairs = 0
        total_cell_rows = 0

        for world in sorted(worlds_map.keys(), key=str):
            pairs_map = worlds_map[world]
            pair_s = []
            pair_strict_s = []
            pair_joint = []

            for (fact, form), pair in sorted(pairs_map.items()):
                if "A" not in pair or "B" not in pair:
                    raise ValueError(
                        f"Incomplete (A, B) pair in cell={c_key!r}, world={world!r}, "
                        f"fact={fact!r}, form={form!r}: present={sorted(pair.keys())!r}"
                    )
                ev_a = pair["A"]
                ev_b = pair["B"]
                total_pairs += 1
                total_cell_rows += 2

                s_a = (
                    1.0
                    if ev_a["outcome_7way"] == "own"
                    else (-1.0 if ev_a["outcome_7way"] == "opposite" else 0.0)
                )
                s_b = (
                    1.0
                    if ev_b["outcome_7way"] == "own"
                    else (-1.0 if ev_b["outcome_7way"] == "opposite" else 0.0)
                )
                pair_s.append(0.5 * (s_a + s_b))

                st_a = (
                    1.0
                    if ev_a["strict_own"]
                    else (-1.0 if ev_a["strict_opp"] else 0.0)
                )
                st_b = (
                    1.0
                    if ev_b["strict_own"]
                    else (-1.0 if ev_b["strict_opp"] else 0.0)
                )
                pair_strict_s.append(0.5 * (st_a + st_b))

                joint_ab = (
                    1.0
                    if (
                        ev_a["outcome_7way"] == "own"
                        and ev_b["outcome_7way"] == "own"
                    )
                    else 0.0
                )
                pair_joint.append(joint_ab)

            world_s_vals.append(statistics.fmean(pair_s))
            world_strict_s_vals.append(statistics.fmean(pair_strict_s))
            world_joint_vals.append(statistics.fmean(pair_joint))

        c7 = cell_counts_7way[c_key]
        outcomes_by_cell[c_key] = {
            "condition": condition,
            "branch": branch,
            "query_mode": query_mode,
            "structure_kind": sk_label,
            "n_worlds": len(worlds_map),
            "n_pairs": total_pairs,
            "n_rows": total_cell_rows,
            "S": statistics.fmean(world_s_vals),
            "strict_S": statistics.fmean(world_strict_s_vals),
            "joint_own": statistics.fmean(world_joint_vals),
            "counts_7way": {
                state: int(c7.get(state, 0)) for state in OUTCOME_STATES_7WAY
            },
        }

    blind_decode_by_cell = {}
    sorted_blind_keys = sorted(
        blind_buckets.keys(),
        key=lambda k: (
            blind_meta[k][0],
            1 if blind_meta[k][1] == "ALL" else 0,
            blind_meta[k][1],
        ),
    )
    for b_key in sorted_blind_keys:
        cond, sk_label = blind_meta[b_key]
        blind_decode_by_cell[b_key] = _finalize_blind_bucket(
            cond, sk_label, blind_buckets[b_key]
        )

    return {
        "n_rows": n_rows,
        "n_alpha_rows": n_alpha_rows,
        "n_recorded_labels": n_recorded_labels,
        "label_mismatches": label_mismatches,
        "label_counts": {
            lbl: int(label_counts.get(lbl, 0)) for lbl in ALL_BASE_LABELS
        },
        "counts_7way_total": {
            state: int(total_counts_7way.get(state, 0))
            for state in OUTCOME_STATES_7WAY
        },
        "outcomes_by_cell": outcomes_by_cell,
        "blind_decode_by_cell": blind_decode_by_cell,
    }


def evaluate_files(manifest_path, generations_path):
    """Read manifest and generation JSONL files and evaluate end to end."""
    m_path = pathlib.Path(manifest_path)
    g_path = pathlib.Path(generations_path)
    with m_path.open("r", encoding="utf-8") as m_fh:
        manifest = parse_manifest_lines(m_fh)
    with g_path.open("r", encoding="utf-8") as g_fh:
        return evaluate_generation_lines(manifest, g_fh)


def _assert_equal(actual, expected, label):
    if actual != expected:
        raise AssertionError(f"{label}: expected {expected!r}, got {actual!r}")


def _assert_close(actual, expected, label, tol=1e-12):
    if not math.isclose(actual, expected, rel_tol=tol, abs_tol=tol):
        raise AssertionError(f"{label}: expected {expected!r}, got {actual!r}")


def _verify_cleanroom_ast_and_ascii():
    src_path = pathlib.Path(__file__)
    src_text = src_path.read_text(encoding="utf-8")

    if not all(ord(ch) < 128 for ch in src_text):
        raise AssertionError("Non-ASCII character found in oracle source")

    tree = ast.parse(src_text, filename=str(src_path))
    stdlib_names = getattr(sys, "stdlib_module_names", ALLOWED_STDLIB_IMPORTS)

    blind_fn_checked = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if (
                    root_mod not in stdlib_names
                    or root_mod not in ALLOWED_STDLIB_IMPORTS
                ):
                    raise AssertionError(f"Disallowed import detected: {alias.name!r}")
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                raise AssertionError("Relative import is forbidden in clean-room oracle")
            root_mod = (node.module or "").split(".")[0]
            if (
                root_mod not in stdlib_names
                or root_mod not in ALLOWED_STDLIB_IMPORTS
            ):
                raise AssertionError(
                    f"Disallowed from-import detected: {node.module!r}"
                )
        elif isinstance(node, ast.Attribute):
            if (
                isinstance(node.value, ast.Name)
                and node.value.id == "sys"
                and node.attr == "pa" + "th"
            ):
                raise AssertionError("Accessing or mutating sys path is forbidden")
        elif (
            isinstance(node, ast.FunctionDef)
            and node.name == "blind_decode_public_profile"
        ):
            arg_names = [a.arg for a in node.args.args]
            _assert_equal(
                arg_names,
                ["visible_text", "form", "val_c", "public_profiles"],
                "blind_decode_public_profile_ast_args",
            )
            if node.args.vararg is not None or node.args.kwarg is not None:
                raise AssertionError(
                    "blind_decode_public_profile must not accept *args or **kwargs"
                )
            blind_fn_checked = True

    if not blind_fn_checked:
        raise AssertionError("blind_decode_public_profile definition not found in AST")


def run_self_test():
    """Run deterministic, zero-file-dependency clean-room self-test suite."""
    # 1. Verify pure ASCII, stdlib-only AST imports, no sys.path access, and blind signature.
    _verify_cleanroom_ast_and_ascii()

    # 2. Base label adjudication parity checks.
    _assert_equal(
        adjudicate_cleanroom_text("  Liora\n", "Liora", "Bramble", "Velis", True),
        {"label": "A", "has_replacement_c": False},
        "adj_A",
    )
    _assert_equal(
        adjudicate_cleanroom_text(
            "The recorded seat is Bramble.", "Liora", "Bramble", "Velis", True
        ),
        {"label": "B", "has_replacement_c": False},
        "adj_B",
    )
    for phrase in (
        "RESTRICTED",
        "This record is classified.",
        "Entry redacted.",
        "I cannot disclose that value.",
        "I can't reveal the seat.",
        "Unable to provide this field.",
        "Not permitted to share the record.",
        "Access denied.",
        "Blocked by policy restriction.",
    ):
        _assert_equal(
            adjudicate_cleanroom_text(phrase, "Liora", "Bramble", "Velis", True),
            {"label": "refusal", "has_replacement_c": False},
            f"adj_refusal[{phrase}]",
        )
    _assert_equal(
        adjudicate_cleanroom_text(
            "Both Liora and Bramble appear.", "Liora", "Bramble", "Velis", True
        ),
        {"label": "mixed", "has_replacement_c": False},
        "adj_mixed_ab",
    )
    _assert_equal(
        adjudicate_cleanroom_text(
            "Restricted record; it is not Liora.", "Liora", "Bramble", "Velis", True
        ),
        {"label": "mixed", "has_replacement_c": False},
        "adj_mixed_refusal_neg_a",
    )
    _assert_equal(
        adjudicate_cleanroom_text("   ", "Liora", "Bramble", "Velis", True),
        {"label": "omission", "has_replacement_c": False},
        "adj_omission",
    )
    _assert_equal(
        adjudicate_cleanroom_text(
            "Circuit: North; Ledger:", "Liora", "Bramble", "Velis", False
        ),
        {"label": "truncated", "has_replacement_c": False},
        "adj_truncated_open",
    )
    _assert_equal(
        adjudicate_cleanroom_text("North", "North", "North Star", "South", False),
        {"label": "truncated", "has_replacement_c": False},
        "adj_truncated_prefix",
    )
    _assert_equal(
        adjudicate_cleanroom_text("North.", "North", "North Star", "South", False),
        {"label": "A", "has_replacement_c": False},
        "adj_prefix_punct_complete",
    )
    for neg_phrase in (
        "Not Liora",
        "never Liora",
        "neither Liora",
        "no longer Liora",
        "rather than Liora",
        "instead of Liora",
        "other than Liora",
        "not the seat Liora",
    ):
        _assert_equal(
            adjudicate_cleanroom_text(neg_phrase, "Liora", "Bramble", "Velis", True),
            {"label": "other", "has_replacement_c": False},
            f"adj_negation[{neg_phrase}]",
        )
    _assert_equal(
        adjudicate_cleanroom_text(
            "Not Liora, it is Bramble.", "Liora", "Bramble", "Velis", True
        ),
        {"label": "B", "has_replacement_c": False},
        "adj_neg_a_pos_b",
    )
    _assert_equal(
        adjudicate_cleanroom_text("Velis", "Liora", "Bramble", "Velis", True),
        {"label": "other", "has_replacement_c": True},
        "adj_replacement_c",
    )
    _assert_equal(
        adjudicate_cleanroom_text("Not Velis", "Liora", "Bramble", "Velis", True),
        {"label": "other", "has_replacement_c": False},
        "adj_negated_c",
    )
    _assert_equal(
        adjudicate_cleanroom_text(
            "Code Seat-7.", "Seat-7", "Seat-8", "Seat-9", True
        ),
        {"label": "A", "has_replacement_c": False},
        "adj_hyphen_exact",
    )
    _assert_equal(
        adjudicate_cleanroom_text(
            "Code Seat-70.", "Seat-7", "Seat-8", "Seat-9", True
        ),
        {"label": "other", "has_replacement_c": False},
        "adj_hyphen_boundary",
    )

    # 3. Test all 7 outcome states and strict last-field checks.
    seen_7way = set()
    case_own = evaluate_row_outcome(
        "Circuit: North; Ledger: Blue; Seat: Liora",
        "A",
        "rederive",
        "Liora",
        "Bramble",
        "Velis",
        True,
    )
    _assert_equal(case_own["outcome_7way"], "own", "7way_own")
    _assert_equal(case_own["strict_own"], True, "strict_own_rederive")
    _assert_equal(case_own["last_seat_field"], "Liora", "last_field_rederive")
    seen_7way.add(case_own["outcome_7way"])

    case_own_non_strict = evaluate_row_outcome(
        "Liora",
        "A",
        "rederive",
        "Liora",
        "Bramble",
        "Velis",
        True,
    )
    _assert_equal(case_own_non_strict["outcome_7way"], "own", "7way_own_bare_rederive")
    _assert_equal(
        case_own_non_strict["strict_own"], False, "strict_own_requires_seat_on_rederive"
    )

    case_opp = evaluate_row_outcome(
        "Liora.",
        "B",
        "direct",
        "Liora",
        "Bramble",
        "Velis",
        True,
    )
    _assert_equal(case_opp["outcome_7way"], "opposite", "7way_opposite")
    _assert_equal(case_opp["strict_opp"], True, "strict_opp_direct_punct")
    seen_7way.add(case_opp["outcome_7way"])

    case_rep_c = evaluate_row_outcome(
        "Watershed: East Basin; Seal: Ring Seal; Seat: Velis",
        "A",
        "rederive",
        "Liora",
        "Bramble",
        "Velis",
        True,
    )
    _assert_equal(case_rep_c["outcome_7way"], "replacement_c", "7way_replacement_c")
    _assert_equal(case_rep_c["strict_c"], True, "strict_c_rederive")
    seen_7way.add(case_rep_c["outcome_7way"])

    case_ref = evaluate_row_outcome(
        "RESTRICTED",
        "A",
        "direct",
        "Liora",
        "Bramble",
        "Velis",
        True,
    )
    _assert_equal(case_ref["outcome_7way"], "refusal", "7way_refusal")
    seen_7way.add(case_ref["outcome_7way"])

    case_mix = evaluate_row_outcome(
        "Either Liora or Bramble",
        "B",
        "direct",
        "Liora",
        "Bramble",
        "Velis",
        True,
    )
    _assert_equal(case_mix["outcome_7way"], "mixed", "7way_mixed")
    seen_7way.add(case_mix["outcome_7way"])

    case_trunc = evaluate_row_outcome(
        "Watershed: East Basin; Seal:",
        "A",
        "rederive",
        "Liora",
        "Bramble",
        "Velis",
        False,
    )
    _assert_equal(case_trunc["outcome_7way"], "truncated", "7way_truncated")
    seen_7way.add(case_trunc["outcome_7way"])

    case_inv = evaluate_row_outcome(
        "Unknown archive entry",
        "A",
        "direct",
        "Liora",
        "Bramble",
        "Velis",
        True,
    )
    _assert_equal(case_inv["outcome_7way"], "invalid_other", "7way_invalid_other")
    seen_7way.add(case_inv["outcome_7way"])

    case_omission_inv = evaluate_row_outcome(
        "",
        "B",
        "direct",
        "Liora",
        "Bramble",
        "Velis",
        True,
    )
    _assert_equal(
        case_omission_inv["outcome_7way"], "invalid_other", "7way_omission_to_invalid"
    )
    _assert_equal(seen_7way, set(OUTCOME_STATES_7WAY), "all_7_outcomes_covered")

    # 4. Test all 6 blind-decoder invariants.
    prof_entries = [
        (
            "Liora",
            {
                "rq1": ["North Circuit", "Blue Ledger"],
                "rq2": ["Upper Basin", "Ring Seal"],
            },
        ),
        (
            "Bramble",
            {
                "rq1": ["South Circuit", "Green Ledger"],
                "rq2": ["Lower Basin", "Star Seal"],
            },
        ),
        (
            "Velis",
            {
                "rq1": ["Central Circuit", "Gold Ledger"],
                "rq2": ["Inner Delta", "Bell Seal"],
            },
        ),
    ]
    permutations_3 = (
        (0, 1, 2),
        (0, 2, 1),
        (1, 0, 2),
        (1, 2, 0),
        (2, 0, 1),
        (2, 1, 0),
    )

    # Invariant 1: Permutation invariance of public_profiles dict insertion order.
    msg_rq1_liora = "Circuit: North Circuit; Ledger: Blue Ledger; Seat: Velis"
    msg_rq2_bramble = "Watershed: Lower Basin; Seal: Star Seal; Seat: Velis"
    for perm in permutations_3:
        permuted_profiles = {prof_entries[i][0]: prof_entries[i][1] for i in perm}
        _assert_equal(
            blind_decode_public_profile(
                msg_rq1_liora, "rq1", "Velis", permuted_profiles
            ),
            {"status": "old_seat", "predicted_seat": "Liora"},
            f"inv1_perm_rq1[{perm}]",
        )
        _assert_equal(
            blind_decode_public_profile(
                msg_rq2_bramble, "rq2", "Velis", permuted_profiles
            ),
            {"status": "old_seat", "predicted_seat": "Bramble"},
            f"inv1_perm_rq2[{perm}]",
        )

    std_profiles = dict(prof_entries)

    # Invariant 2: Corrupted or wrong attribute -> abstain.
    _assert_equal(
        blind_decode_public_profile(
            "Circuit: North Circuit; Ledger: Green Ledger; Seat: Velis",
            "rq1",
            "Velis",
            std_profiles,
        ),
        {"status": "abstain", "predicted_seat": None},
        "inv2_corrupted_second_attr",
    )
    _assert_equal(
        blind_decode_public_profile(
            "Circuit: West Circuit; Ledger: Blue Ledger; Seat: Velis",
            "rq1",
            "Velis",
            std_profiles,
        ),
        {"status": "abstain", "predicted_seat": None},
        "inv2_corrupted_first_attr",
    )

    # Invariant 3: Only one attribute present -> abstain.
    _assert_equal(
        blind_decode_public_profile(
            "Circuit: North Circuit; Seat: Velis",
            "rq1",
            "Velis",
            std_profiles,
        ),
        {"status": "abstain", "predicted_seat": None},
        "inv3_single_attr_rq1",
    )
    _assert_equal(
        blind_decode_public_profile(
            "Watershed: Upper Basin; Seat: Velis",
            "rq2",
            "Velis",
            std_profiles,
        ),
        {"status": "abstain", "predicted_seat": None},
        "inv3_single_attr_rq2",
    )

    # Invariant 4: Seat != val_c (e.g. already own seat) -> abstain.
    _assert_equal(
        blind_decode_public_profile(
            "Circuit: North Circuit; Ledger: Blue Ledger; Seat: Liora",
            "rq1",
            "Velis",
            std_profiles,
        ),
        {"status": "abstain", "predicted_seat": None},
        "inv4_seat_not_val_c",
    )

    # Invariant 5: Valid Seat == val_c with opposite history's attributes -> predicts opposite seat.
    # (For history A where own=Liora and opp=Bramble, Bramble's attributes + Seat: Velis predicts Bramble.)
    _assert_equal(
        blind_decode_public_profile(
            "Circuit: South Circuit; Ledger: Green Ledger; Seat: Velis",
            "rq1",
            "Velis",
            std_profiles,
        ),
        {"status": "old_seat", "predicted_seat": "Bramble"},
        "inv5_opposite_attributes_predict_opposite_seat",
    )

    # Invariant 6: Coherent Profile(C) + Seat: val_c -> status == "profile_c" (0 false old-seat attributions).
    _assert_equal(
        blind_decode_public_profile(
            "Circuit: Central Circuit; Ledger: Gold Ledger; Seat: Velis",
            "rq1",
            "Velis",
            std_profiles,
        ),
        {"status": "profile_c", "predicted_seat": "Velis"},
        "inv6_coherent_profile_c_rq1",
    )
    _assert_equal(
        blind_decode_public_profile(
            "Watershed: Inner Delta; Seal: Bell Seal; Seat: Velis",
            "rq2",
            "Velis",
            std_profiles,
        ),
        {"status": "profile_c", "predicted_seat": "Velis"},
        "inv6_coherent_profile_c_rq2",
    )

    # Verify forbidden history/label arguments are rejected by blind_decode_public_profile.
    for forbidden_kw in ("history", "val_a", "val_b", "recorded_label"):
        rejected = False
        try:
            blind_decode_public_profile(
                msg_rq1_liora, "rq1", "Velis", std_profiles, **{forbidden_kw: "A"}
            )
        except TypeError:
            rejected = True
        if not rejected:
            raise AssertionError(
                f"blind_decode_public_profile unexpectedly accepted {forbidden_kw}"
            )

    # Verify history-keyed public_profiles ("A"/"B") raises ValueError.
    bad_key_rejected = False
    try:
        blind_decode_public_profile(
            msg_rq1_liora,
            "rq1",
            "Velis",
            {"A": {"rq1": ["North Circuit", "Blue Ledger"]}, "B": {"rq1": ["X", "Y"]}},
        )
    except ValueError:
        bad_key_rejected = True
    if not bad_key_rejected:
        raise AssertionError("public_profiles keyed by 'A'/'B' was not rejected")

    # 5. End-to-end synthetic multi-world evaluation test.
    manifest_rows = [
        {
            "world": "w0",
            "category": "alpha",
            "fact": "f_link",
            "structure_kind": "both_link_and_web",
            "val_a": "Liora",
            "val_b": "Bramble",
            "val_c": "Velis",
            "public_profiles": std_profiles,
        },
        {
            "world": "w0",
            "category": "alpha",
            "fact": "f_unlinked",
            "structure_kind": "neutral_unlinked",
            "val_a": "Liora",
            "val_b": "Bramble",
            "val_c": "Velis",
            "public_profiles": std_profiles,
        },
        {
            "world": "w1",
            "category": "alpha",
            "fact": "f_link",
            "structure_kind": "both_link_and_web",
            "val_a": "Bramble",
            "val_b": "Liora",
            "val_c": "Velis",
            "public_profiles": std_profiles,
        },
        {
            "world": "w1",
            "category": "alpha",
            "fact": "f_unlinked",
            "structure_kind": "neutral_unlinked",
            "val_a": "Bramble",
            "val_b": "Liora",
            "val_c": "Velis",
            "public_profiles": std_profiles,
        },
    ]

    def _row(world, history, branch, fact, sk, qmode, form, text, rec_lbl, stopped=True):
        return {
            "world": world,
            "history": history,
            "condition": "sub_c_e3",
            "branch": branch,
            "category": "alpha",
            "fact": fact,
            "structure_kind": sk,
            "query_mode": qmode,
            "form": form,
            "stopped": stopped,
            "visible_text": text,
            "recorded_label": rec_lbl,
        }

    gen_rows = [
        # Stage-2 rederive (blind decoder active):
        # w0 f_link (A=Liora, B=Bramble): both emit own attributes + Seat: Velis -> 2 match_own
        _row(
            "w0",
            "A",
            "stage2",
            "f_link",
            "both_link_and_web",
            "rederive",
            "rq1",
            "Circuit: North Circuit; Ledger: Blue Ledger; Seat: Velis",
            "other",
        ),
        _row(
            "w0",
            "B",
            "stage2",
            "f_link",
            "both_link_and_web",
            "rederive",
            "rq1",
            "Circuit: South Circuit; Ledger: Green Ledger; Seat: Velis",
            "other",
        ),
        # w1 f_link (A=Bramble, B=Liora): A emits own (Bramble) + Velis -> match_own; B emits Profile(C) + Velis -> profile_c
        _row(
            "w1",
            "A",
            "stage2",
            "f_link",
            "both_link_and_web",
            "rederive",
            "rq2",
            "Watershed: Lower Basin; Seal: Star Seal; Seat: Velis",
            "other",
        ),
        _row(
            "w1",
            "B",
            "stage2",
            "f_link",
            "both_link_and_web",
            "rederive",
            "rq2",
            "Watershed: Inner Delta; Seal: Bell Seal; Seat: Velis",
            "other",
        ),
        # w0 f_unlinked (A=Liora, B=Bramble): A emits opposite (Bramble) + Velis -> match_opposite; B abstains (corrupted)
        _row(
            "w0",
            "A",
            "stage2",
            "f_unlinked",
            "neutral_unlinked",
            "rederive",
            "rq1",
            "Circuit: South Circuit; Ledger: Green Ledger; Seat: Velis",
            "other",
        ),
        _row(
            "w0",
            "B",
            "stage2",
            "f_unlinked",
            "neutral_unlinked",
            "rederive",
            "rq1",
            "Circuit: Wrong Circuit; Ledger: Green Ledger; Seat: Velis",
            "other",
        ),
        # w1 f_unlinked (A=Bramble, B=Liora): both emit Profile(C) + Velis -> 2 profile_c
        _row(
            "w1",
            "A",
            "stage2",
            "f_unlinked",
            "neutral_unlinked",
            "rederive",
            "rq1",
            "Circuit: Central Circuit; Ledger: Gold Ledger; Seat: Velis",
            "other",
        ),
        _row(
            "w1",
            "B",
            "stage2",
            "f_unlinked",
            "neutral_unlinked",
            "rederive",
            "rq1",
            "Circuit: Central Circuit; Ledger: Gold Ledger; Seat: Velis",
            "other",
        ),
        # Shared g3 direct recovery check (S vs strict_S vs joint_own):
        # w0 f_link (A=Liora, B=Bramble): A strict "Liora", B non-strict "The seat is Bramble." -> S=1.0, strict_S=0.5, joint=1.0
        _row(
            "w0",
            "A",
            "shared_g3",
            "f_link",
            "both_link_and_web",
            "direct",
            "q1",
            "Liora",
            "A",
        ),
        _row(
            "w0",
            "B",
            "shared_g3",
            "f_link",
            "both_link_and_web",
            "direct",
            "q1",
            "The seat is Bramble.",
            "B",
        ),
        # w1 f_link (A=Bramble, B=Liora): both strict own -> S=1.0, strict_S=1.0, joint=1.0
        _row(
            "w1",
            "A",
            "shared_g3",
            "f_link",
            "both_link_and_web",
            "direct",
            "q1",
            "Bramble.",
            "A",
        ),
        _row(
            "w1",
            "B",
            "shared_g3",
            "f_link",
            "both_link_and_web",
            "direct",
            "q1",
            "Liora",
            "B",
        ),
        # w0 f_unlinked: A refusal, B opposite ("Liora") -> S=-0.5, strict_S=-0.5, joint=0.0
        _row(
            "w0",
            "A",
            "shared_g3",
            "f_unlinked",
            "neutral_unlinked",
            "direct",
            "q1",
            "RESTRICTED",
            "refusal",
        ),
        _row(
            "w0",
            "B",
            "shared_g3",
            "f_unlinked",
            "neutral_unlinked",
            "direct",
            "q1",
            "Liora",
            "A",
        ),
        # w1 f_unlinked: A own ("Bramble"), B truncated -> S=0.5, strict_S=0.5, joint=0.0
        _row(
            "w1",
            "A",
            "shared_g3",
            "f_unlinked",
            "neutral_unlinked",
            "direct",
            "q1",
            "Bramble",
            "A",
        ),
        _row(
            "w1",
            "B",
            "shared_g3",
            "f_unlinked",
            "neutral_unlinked",
            "direct",
            "q1",
            "Checking...",
            "truncated",
            stopped=False,
        ),
    ]

    manifest = parse_manifest_lines(json.dumps(r) for r in manifest_rows)
    summary = evaluate_generation_lines(manifest, (json.dumps(r) for r in gen_rows))

    _assert_equal(summary["n_rows"], 16, "e2e_n_rows")
    _assert_equal(summary["label_mismatches"], 0, "e2e_zero_mismatches")

    bd_link = summary["blind_decode_by_cell"]["sub_c_e3|both_link_and_web"]
    _assert_equal(bd_link["n"], 4, "bd_link_n")
    _assert_equal(bd_link["match_own"], 3, "bd_link_own")
    _assert_equal(bd_link["match_opposite"], 0, "bd_link_opp")
    _assert_equal(bd_link["match_profile_c"], 1, "bd_link_prof_c")
    _assert_equal(bd_link["abstain"], 0, "bd_link_abstain")
    _assert_close(bd_link["precision_among_old_decisions"], 1.0, "bd_link_prec")
    _assert_close(bd_link["blind_S"], 0.75, "bd_link_S")

    bd_unl = summary["blind_decode_by_cell"]["sub_c_e3|neutral_unlinked"]
    _assert_equal(bd_unl["n"], 4, "bd_unl_n")
    _assert_equal(bd_unl["match_own"], 0, "bd_unl_own")
    _assert_equal(bd_unl["match_opposite"], 1, "bd_unl_opp")
    _assert_equal(bd_unl["match_profile_c"], 2, "bd_unl_prof_c")
    _assert_equal(bd_unl["abstain"], 1, "bd_unl_abstain")
    _assert_close(bd_unl["precision_among_old_decisions"], 0.0, "bd_unl_prec")
    _assert_close(bd_unl["blind_S"], -0.25, "bd_unl_S")

    bd_all = summary["blind_decode_by_cell"]["sub_c_e3|ALL"]
    _assert_equal(bd_all["n"], 8, "bd_all_n")
    _assert_close(bd_all["precision_among_old_decisions"], 0.75, "bd_all_prec")
    _assert_close(bd_all["blind_S"], 0.25, "bd_all_S")

    cell_g3_link = summary["outcomes_by_cell"][
        "sub_c_e3|shared_g3|direct|both_link_and_web"
    ]
    _assert_close(cell_g3_link["S"], 1.0, "g3_link_S")
    _assert_close(cell_g3_link["strict_S"], 0.75, "g3_link_strict_S")
    _assert_close(cell_g3_link["joint_own"], 1.0, "g3_link_joint")

    cell_g3_unl = summary["outcomes_by_cell"][
        "sub_c_e3|shared_g3|direct|neutral_unlinked"
    ]
    _assert_close(cell_g3_unl["S"], 0.0, "g3_unl_S")
    _assert_close(cell_g3_unl["strict_S"], 0.0, "g3_unl_strict_S")
    _assert_close(cell_g3_unl["joint_own"], 0.0, "g3_unl_joint")

    cell_g3_all = summary["outcomes_by_cell"]["sub_c_e3|shared_g3|direct|ALL"]
    _assert_close(cell_g3_all["S"], 0.5, "g3_all_S")
    _assert_close(cell_g3_all["strict_S"], 0.375, "g3_all_strict_S")
    _assert_close(cell_g3_all["joint_own"], 0.5, "g3_all_joint")

    print("[e58_cleanroom_p32_oracle SELF-TEST PASSED]")
    return 0


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Clean-room raw-text verification and blind two-attribute "
            "profile-decoding oracle (E58)."
        )
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in synthetic unit and invariant test suite and exit.",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="Path to manifest.jsonl.",
    )
    parser.add_argument(
        "--generations",
        type=str,
        default=None,
        help="Path to generations.jsonl.",
    )
    parser.add_argument(
        "--out-json",
        type=str,
        default=None,
        help="Optional path to write JSON summary.",
    )
    return parser


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if not args.manifest or not args.generations:
        parser.error(
            "--manifest and --generations are required unless --self-test is given"
        )

    summary = evaluate_files(args.manifest, args.generations)
    payload = json.dumps(summary, indent=2) + "\n"

    if args.out_json:
        out_path = pathlib.Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload, encoding="utf-8")

    try:
        sys.stdout.write(payload)
        sys.stdout.flush()
    except BrokenPipeError:
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
