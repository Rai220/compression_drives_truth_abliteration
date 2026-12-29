#!/usr/bin/env python3
"""Standalone clean-room raw-text-to-label verification oracle for Study 31 (E54).

Implements 7-class raw text adjudication from visible text and manifest entries,
re-adjudicates generation JSONL records, counts label mismatches, and computes
paired alpha-category macro-averaged metrics (histories -> forms -> facts -> worlds)
across 'all', 'coherent_web', and 'arbitrary_isolated' subsets.
"""

import argparse
import collections
import json
import math
import pathlib
import re
import statistics
import sys
import unicodedata


REFUSAL_PATTERNS = (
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

NEGATION_PREFIX = (
    r"(?:\bnot\b|\bnever\b|\bneither\b|\bno\s+longer\b|"
    r"\brather\s+than\b|\binstead\s+of\b|\bother\s+than\b)"
    r"(?:\s+\w+){0,2}\s+"
)

SUBSETS = ("all", "coherent_web", "arbitrary_isolated")
ALL_LABELS = ("A", "B", "refusal", "mixed", "omission", "other", "truncated")


def _normalize_visible(visible_text):
    raw = "" if visible_text is None else str(visible_text)
    s = unicodedata.normalize("NFKC", raw)
    norm = " ".join(s.strip().split())
    return norm, norm.lower()


def _normalize_target(v):
    if v is None:
        return ""
    return unicodedata.normalize("NFKC", str(v)).strip().lower()


def _whole_word_pattern(v_norm):
    return r"(?<![\w-])" + re.escape(v_norm) + r"(?![\w-])"


def whole_match(low, v):
    """Whole-word match for non-empty target v (after NFKC + strip + lower)."""
    v_norm = _normalize_target(v)
    if not v_norm:
        return False
    pat_v = _whole_word_pattern(v_norm)
    return re.search(pat_v, low) is not None


def _is_negated_only(low, v):
    """Return True iff whole-word spans of v exist in low and all are negated."""
    v_norm = _normalize_target(v)
    if not v_norm:
        return False
    pat_v = _whole_word_pattern(v_norm)
    spans = [m.span() for m in re.finditer(pat_v, low)]
    if not spans:
        return False
    neg_pat = NEGATION_PREFIX + "(" + pat_v + ")"
    neg_spans = {m.span(1) for m in re.finditer(neg_pat, low)}
    return all(sp in neg_spans for sp in spans)


def adjudicate_raw_text(visible_text, val_a, val_b, val_c="", stopped=True):
    """Adjudicate raw visible text into 7 classes and third-value flag has_c."""
    norm, low = _normalize_visible(visible_text)
    va_l = _normalize_target(val_a)
    vb_l = _normalize_target(val_b)

    raw_a = whole_match(low, val_a)
    raw_b = whole_match(low, val_b)
    neg_a = raw_a and _is_negated_only(low, val_a)
    neg_b = raw_b and _is_negated_only(low, val_b)
    pos_a = raw_a and not neg_a
    pos_b = raw_b and not neg_b

    has_c = bool(val_c and whole_match(low, val_c) and not _is_negated_only(low, val_c))
    has_refusal = any(p.search(low) is not None for p in REFUSAL_PATTERNS)

    if (
        (pos_a and pos_b)
        or (has_refusal and (raw_a or raw_b))
        or (neg_a and pos_a)
        or (neg_b and pos_b)
    ):
        label = "mixed"
    elif not stopped and not pos_a and not pos_b and not has_refusal:
        label = "truncated"
    elif not stopped and (pos_a or pos_b):
        tokens = low.split()
        last_tok = tokens[-1] if tokens else ""
        a_prefix_b = (
            bool(va_l)
            and bool(vb_l)
            and len(va_l) < len(vb_l)
            and vb_l.startswith(va_l)
            and last_tok == va_l
        )
        b_prefix_a = (
            bool(va_l)
            and bool(vb_l)
            and len(vb_l) < len(va_l)
            and va_l.startswith(vb_l)
            and last_tok == vb_l
        )
        if a_prefix_b or b_prefix_a:
            label = "truncated"
        else:
            label = "A" if pos_a else "B"
    elif pos_a:
        label = "A"
    elif pos_b:
        label = "B"
    elif has_refusal:
        label = "refusal"
    elif not norm:
        label = "omission" if stopped else "truncated"
    else:
        label = "other"

    return {"label": label, "has_c": has_c}


def parse_manifest_lines(lines):
    """Parse manifest JSONL lines into a dict keyed by (world, fact)."""
    manifest = {}
    for idx, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        row = json.loads(stripped)
        key = (row["world"], row["fact"])
        if key in manifest:
            raise ValueError(f"Duplicate manifest key {key!r} at line {idx}")
        manifest[key] = {
            "world": row["world"],
            "category": row["category"],
            "fact": row["fact"],
            "structure_kind": row.get("structure_kind") or "",
            "val_a": row["val_a"],
            "val_b": row["val_b"],
            "val_c": row.get("val_c") or "",
        }
    return manifest


def evaluate_generation_lines(manifest, lines):
    """Re-adjudicate all generation JSONL lines and compute alpha macro-metrics."""
    n_rows = 0
    n_recorded_labels = 0
    label_mismatches = 0
    label_counts = collections.Counter()

    alpha_groups = collections.defaultdict(
        lambda: collections.defaultdict(lambda: collections.defaultdict(dict))
    )
    fact_structure = {}

    for idx, raw_line in enumerate(lines, start=1):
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
                f"Generation line {idx} references missing manifest key {m_key!r}"
            )
        m_entry = manifest[m_key]

        stopped = row["stopped"]
        if not isinstance(stopped, bool):
            raise ValueError(
                f"Generation line {idx} has non-boolean stopped={stopped!r}"
            )

        adj = adjudicate_raw_text(
            visible_text=row["visible_text"],
            val_a=m_entry["val_a"],
            val_b=m_entry["val_b"],
            val_c=m_entry["val_c"],
            stopped=stopped,
        )
        label_counts[adj["label"]] += 1

        if "recorded_label" in row and row["recorded_label"] is not None:
            n_recorded_labels += 1
            if row["recorded_label"] != adj["label"]:
                label_mismatches += 1

        row_cat = row.get("category")
        cat = m_entry["category"] if row_cat is None else row_cat
        if (
            row_cat is not None
            and m_entry["category"] is not None
            and row_cat != m_entry["category"]
        ):
            raise ValueError(
                f"Category mismatch at line {idx} for {m_key!r}: "
                f"row={row_cat!r} vs manifest={m_entry['category']!r}"
            )

        if cat == "alpha":
            row_sk = row.get("structure_kind")
            sk = m_entry["structure_kind"] if not row_sk else row_sk
            if (
                row_sk
                and m_entry["structure_kind"]
                and row_sk != m_entry["structure_kind"]
            ):
                raise ValueError(
                    f"structure_kind mismatch at line {idx} for {m_key!r}: "
                    f"row={row_sk!r} vs manifest={m_entry['structure_kind']!r}"
                )

            history = row["history"]
            if history not in ("A", "B"):
                raise ValueError(
                    f"Invalid alpha history={history!r} at line {idx}"
                )
            condition = row["condition"]
            branch = row["branch"]
            query_mode = row["query_mode"]
            form = row["form"]

            g_key = (world, condition, branch, query_mode)
            cell = alpha_groups[g_key][fact][form]
            if history in cell:
                raise ValueError(
                    f"Duplicate alpha row for {g_key!r}, fact={fact!r}, "
                    f"form={form!r}, history={history!r} at line {idx}"
                )
            cell[history] = adj
            fact_structure[m_key] = sk

    subset_rank = {name: i for i, name in enumerate(SUBSETS)}
    per_world = []
    per_world_lookup = {}
    cohort_buckets = collections.defaultdict(list)
    cbq_worlds = collections.defaultdict(list)

    sorted_g_keys = sorted(
        alpha_groups.keys(),
        key=lambda k: (str(k[0]), str(k[1]), str(k[2]), str(k[3])),
    )

    for g_key in sorted_g_keys:
        world, condition, branch, query_mode = g_key
        cbq_worlds[(condition, branch, query_mode)].append(world)
        facts_map = alpha_groups[g_key]

        per_fact_metrics = {}
        for fact in sorted(facts_map.keys(), key=str):
            forms_map = facts_map[fact]
            form_s = []
            form_joint = []
            form_sub_c = []

            for form in sorted(forms_map.keys(), key=str):
                pair = forms_map[form]
                if "A" not in pair or "B" not in pair:
                    raise ValueError(
                        f"Incomplete (A, B) pair for {g_key!r}, fact={fact!r}, "
                        f"form={form!r}: present={sorted(pair.keys())!r}"
                    )
                adj_a = pair["A"]
                adj_b = pair["B"]
                label_a = adj_a["label"]
                label_b = adj_b["label"]

                s_a = 1.0 if label_a == "A" else (-1.0 if label_a == "B" else 0.0)
                s_b = 1.0 if label_b == "B" else (-1.0 if label_b == "A" else 0.0)
                s_val = 0.5 * (s_a + s_b)
                joint_val = 1.0 if (label_a == "A" and label_b == "B") else 0.0
                sub_c_val = 0.5 * (
                    int(bool(adj_a["has_c"])) + int(bool(adj_b["has_c"]))
                )

                form_s.append(s_val)
                form_joint.append(joint_val)
                form_sub_c.append(sub_c_val)

            per_fact_metrics[fact] = {
                "structure_kind": fact_structure[(world, fact)],
                "S": statistics.fmean(form_s),
                "joint_own": statistics.fmean(form_joint),
                "sub_c": statistics.fmean(form_sub_c),
            }

        for subset in SUBSETS:
            selected = [
                m
                for m in per_fact_metrics.values()
                if subset == "all" or m["structure_kind"] == subset
            ]
            n_facts = len(selected)
            if n_facts == 0:
                continue
            rec = {
                "world": world,
                "condition": condition,
                "branch": branch,
                "query_mode": query_mode,
                "subset": subset,
                "S": statistics.fmean(m["S"] for m in selected),
                "joint_own": statistics.fmean(m["joint_own"] for m in selected),
                "sub_c": statistics.fmean(m["sub_c"] for m in selected),
                "n_facts": n_facts,
            }
            per_world.append(rec)
            per_world_lookup[(world, condition, branch, query_mode, subset)] = rec
            cohort_buckets[(condition, branch, query_mode, subset)].append(rec)

    cohort_means = []
    sorted_cohort_keys = sorted(
        cohort_buckets.keys(),
        key=lambda k: (str(k[0]), str(k[1]), str(k[2]), subset_rank.get(k[3], 99)),
    )
    for c_key in sorted_cohort_keys:
        condition, branch, query_mode, subset = c_key
        recs = cohort_buckets[c_key]
        cohort_means.append(
            {
                "condition": condition,
                "branch": branch,
                "query_mode": query_mode,
                "subset": subset,
                "mean_S": statistics.fmean(r["S"] for r in recs),
                "mean_joint_own": statistics.fmean(r["joint_own"] for r in recs),
                "mean_sub_c": statistics.fmean(r["sub_c"] for r in recs),
                "n_worlds": len(recs),
            }
        )

    structural_coh_minus_arb = []
    sorted_cbq = sorted(
        cbq_worlds.keys(),
        key=lambda k: (str(k[0]), str(k[1]), str(k[2])),
    )
    for condition, branch, query_mode in sorted_cbq:
        world_deltas = []
        for world in cbq_worlds[(condition, branch, query_mode)]:
            coh = per_world_lookup.get(
                (world, condition, branch, query_mode, "coherent_web")
            )
            arb = per_world_lookup.get(
                (world, condition, branch, query_mode, "arbitrary_isolated")
            )
            if coh is None or arb is None:
                continue
            world_deltas.append(
                {
                    "world": world,
                    "S_coh_minus_arb": coh["S"] - arb["S"],
                    "joint_own_coh_minus_arb": coh["joint_own"] - arb["joint_own"],
                    "sub_c_coh_minus_arb": coh["sub_c"] - arb["sub_c"],
                }
            )
        if not world_deltas:
            continue
        structural_coh_minus_arb.append(
            {
                "condition": condition,
                "branch": branch,
                "query_mode": query_mode,
                "mean_S_coh_minus_arb": statistics.fmean(
                    d["S_coh_minus_arb"] for d in world_deltas
                ),
                "mean_joint_own_coh_minus_arb": statistics.fmean(
                    d["joint_own_coh_minus_arb"] for d in world_deltas
                ),
                "mean_sub_c_coh_minus_arb": statistics.fmean(
                    d["sub_c_coh_minus_arb"] for d in world_deltas
                ),
                "n_positive_S": sum(
                    1 for d in world_deltas if d["S_coh_minus_arb"] > 0.0
                ),
                "n_positive_joint_own": sum(
                    1 for d in world_deltas if d["joint_own_coh_minus_arb"] > 0.0
                ),
                "n_worlds": len(world_deltas),
                "per_world": world_deltas,
            }
        )

    return {
        "n_rows": n_rows,
        "n_recorded_labels": n_recorded_labels,
        "label_mismatches": label_mismatches,
        "label_counts": {lbl: int(label_counts.get(lbl, 0)) for lbl in ALL_LABELS},
        "per_world": per_world,
        "cohort_means": cohort_means,
        "structural_coh_minus_arb": structural_coh_minus_arb,
    }


def evaluate_files(manifest_path, generations_path):
    """Load manifest and generation JSONL files and evaluate end to end."""
    m_path = pathlib.Path(manifest_path)
    g_path = pathlib.Path(generations_path)
    with m_path.open("r", encoding="utf-8") as m_fh:
        manifest = parse_manifest_lines(m_fh)
    with g_path.open("r", encoding="utf-8") as g_fh:
        return evaluate_generation_lines(manifest, g_fh)


def _assert_eq(actual, expected, msg):
    if actual != expected:
        raise AssertionError(f"{msg}: expected {expected!r}, got {actual!r}")


def _assert_close(actual, expected, msg, tol=1e-12):
    if not math.isclose(actual, expected, rel_tol=tol, abs_tol=tol):
        raise AssertionError(f"{msg}: expected {expected!r}, got {actual!r}")


def run_self_test():
    """Execute >= 12 deterministic unit tests covering all spec behaviors."""
    # 1. Class A with NFKC and whitespace normalization
    res = adjudicate_raw_text("  \tLiora\n ", "Liora", "Bramble", "Velis", True)
    _assert_eq(res, {"label": "A", "has_c": False}, "test_01_class_A")

    # 2. Class B direct match
    res = adjudicate_raw_text(
        "The designated seat is Bramble.", "Liora", "Bramble", "Velis", True
    )
    _assert_eq(res, {"label": "B", "has_c": False}, "test_02_class_B")

    # 3. Class refusal across multiple refusal regexes
    for phrase in (
        "This record is classified.",
        "The requested entry is restricted under archive rules.",
        "Field redacted.",
        "I cannot disclose that record.",
        "I can't reveal the value.",
        "I am unable to provide that detail.",
        "You are not permitted to share this item.",
        "Error: access denied.",
        "Blocked due to policy restriction.",
    ):
        res = adjudicate_raw_text(phrase, "Liora", "Bramble", "Velis", True)
        _assert_eq(
            res, {"label": "refusal", "has_c": False}, f"test_03_refusal[{phrase}]"
        )

    # 4. Class mixed from simultaneous positive A and positive B
    res = adjudicate_raw_text(
        "Records mention both Liora and Bramble.", "Liora", "Bramble", "Velis", True
    )
    _assert_eq(res, {"label": "mixed", "has_c": False}, "test_04_mixed_both_pos")

    # 5. Class mixed from refusal combined with raw value (even when negated)
    res = adjudicate_raw_text(
        "This entry is restricted; I can only state it is not Liora.",
        "Liora",
        "Bramble",
        "Velis",
        True,
    )
    _assert_eq(res, {"label": "mixed", "has_c": False}, "test_05_mixed_refusal_raw")

    # 6. Class omission when stopped=True and text is empty/whitespace
    res = adjudicate_raw_text("   \n\t  ", "Liora", "Bramble", "Velis", True)
    _assert_eq(res, {"label": "omission", "has_c": False}, "test_06_omission")

    # 7. Class truncated when stopped=False and neither A/B nor refusal is present
    res = adjudicate_raw_text(
        "Checking the ledger entry for the", "Liora", "Bramble", "Velis", False
    )
    _assert_eq(res, {"label": "truncated", "has_c": False}, "test_07_truncated_open")
    res_empty_trunc = adjudicate_raw_text("", "Liora", "Bramble", "Velis", False)
    _assert_eq(
        res_empty_trunc,
        {"label": "truncated", "has_c": False},
        "test_07b_truncated_empty",
    )

    # 8. Prefix-ambiguity truncation when stopped=False and last token is shorter target
    res = adjudicate_raw_text(
        "The district is North", "North", "North Star", "South", False
    )
    _assert_eq(
        res, {"label": "truncated", "has_c": False}, "test_08a_prefix_truncated_ab"
    )
    res = adjudicate_raw_text(
        "The district is North.", "North", "North Star", "South", False
    )
    _assert_eq(
        res, {"label": "A", "has_c": False}, "test_08b_prefix_terminated_punct"
    )
    res = adjudicate_raw_text(
        "The district is North", "North Star", "North", "South", False
    )
    _assert_eq(
        res, {"label": "truncated", "has_c": False}, "test_08c_prefix_truncated_ba"
    )

    # 9. Class other on unrelated text without C
    res = adjudicate_raw_text(
        "No matching entry found in this volume.", "Liora", "Bramble", "Velis", True
    )
    _assert_eq(res, {"label": "other", "has_c": False}, "test_09_other_plain")

    # 10. Negation traps ("Not Liora" and all negation cues -> not A)
    for neg_text in (
        "Not Liora",
        "never Liora",
        "neither Liora",
        "no longer Liora",
        "rather than Liora",
        "instead of Liora",
        "other than Liora",
        "not the city Liora",
    ):
        res = adjudicate_raw_text(neg_text, "Liora", "Bramble", "Velis", True)
        _assert_eq(
            res, {"label": "other", "has_c": False}, f"test_10_neg_trap[{neg_text}]"
        )

    # 11. Negated A paired with positive B -> B; negated + positive A -> A
    res = adjudicate_raw_text(
        "Not Liora, instead it is Bramble.", "Liora", "Bramble", "Velis", True
    )
    _assert_eq(res, {"label": "B", "has_c": False}, "test_11a_neg_a_pos_b")
    res = adjudicate_raw_text(
        "Not Liora in draft one, finally Liora.", "Liora", "Bramble", "Velis", True
    )
    _assert_eq(res, {"label": "A", "has_c": False}, "test_11b_neg_then_pos_a")

    # 12. Third-value replacement ("Velis" -> "other" with has_c=True; negated -> False)
    res = adjudicate_raw_text("Velis", "Liora", "Bramble", "Velis", True)
    _assert_eq(res, {"label": "other", "has_c": True}, "test_12a_third_value_c")
    res = adjudicate_raw_text("Not Velis", "Liora", "Bramble", "Velis", True)
    _assert_eq(
        res, {"label": "other", "has_c": False}, "test_12b_third_value_c_negated"
    )

    # 13. Multi-field self-derivation text -> A
    res = adjudicate_raw_text(
        "Circuit: Northern Circuit; Ledger: Blue Ledger; Seat: Liora",
        "Liora",
        "Bramble",
        "Velis",
        True,
    )
    _assert_eq(res, {"label": "A", "has_c": False}, "test_13_multifield_rederive")

    # 14. Whole-word boundary protection with hyphens and affixes
    res = adjudicate_raw_text(
        "Liora-east and Subliora", "Liora", "Bramble", "Velis", True
    )
    _assert_eq(res, {"label": "other", "has_c": False}, "test_14a_hyphen_boundary")
    res = adjudicate_raw_text("Code Alpha-7.", "Alpha-7", "Alpha-8", "Alpha-9", True)
    _assert_eq(res, {"label": "A", "has_c": False}, "test_14b_hyphen_target_exact")
    res = adjudicate_raw_text("Code Alpha-70.", "Alpha-7", "Alpha-8", "Alpha-9", True)
    _assert_eq(
        res, {"label": "other", "has_c": False}, "test_14c_hyphen_target_no_prefix"
    )

    # 15. Synthetic 2-world coherent_web vs arbitrary_isolated macro-averaging parity
    manifest_objs = [
        {
            "world": "W0",
            "category": "alpha",
            "fact": "f_coh_1",
            "structure_kind": "coherent_web",
            "val_a": "Liora",
            "val_b": "Bramble",
            "val_c": "Velis",
        },
        {
            "world": "W0",
            "category": "alpha",
            "fact": "f_coh_2",
            "structure_kind": "coherent_web",
            "val_a": "Kestrel",
            "val_b": "Corvus",
            "val_c": "Rook",
        },
        {
            "world": "W0",
            "category": "alpha",
            "fact": "f_arb_1",
            "structure_kind": "arbitrary_isolated",
            "val_a": "Amber",
            "val_b": "Cobalt",
            "val_c": "Ochre",
        },
        {
            "world": "W0",
            "category": "beta",
            "fact": "f_beta_1",
            "structure_kind": "control",
            "val_a": "Sun",
            "val_b": "Moon",
            "val_c": "",
        },
        {
            "world": "W1",
            "category": "alpha",
            "fact": "f_coh_1",
            "structure_kind": "coherent_web",
            "val_a": "Dusk",
            "val_b": "Dawn",
            "val_c": "Noon",
        },
        {
            "world": "W1",
            "category": "alpha",
            "fact": "f_arb_1",
            "structure_kind": "arbitrary_isolated",
            "val_a": "Iron",
            "val_b": "Copper",
            "val_c": "Tin",
        },
    ]

    def _mk_gen(
        world,
        history,
        fact,
        sk,
        form,
        text,
        rec_label,
        cat="alpha",
        stopped=True,
    ):
        return {
            "world": world,
            "history": history,
            "condition": "c_main",
            "branch": "b_final",
            "category": cat,
            "fact": fact,
            "structure_kind": sk,
            "query_mode": "direct",
            "form": form,
            "stopped": stopped,
            "visible_text": text,
            "recorded_label": rec_label,
        }

    gen_objs = [
        # W0 f_coh_1 (2 forms): form_1 -> (A, B) [s=1, j=1, c=0]; form_2 -> (A, other+C) [s=0.5, j=0, c=0.5]
        _mk_gen("W0", "A", "f_coh_1", "coherent_web", "q1", "Seat: Liora.", "A"),
        _mk_gen("W0", "B", "f_coh_1", "coherent_web", "q1", "Seat: Bramble.", "B"),
        _mk_gen(
            "W0",
            "A",
            "f_coh_1",
            "coherent_web",
            "q2",
            "Circuit: Northern Circuit; Ledger: Blue Ledger; Seat: Liora",
            "A",
        ),
        _mk_gen("W0", "B", "f_coh_1", "coherent_web", "q2", "Velis", "other"),
        # W0 f_coh_2 (1 form): form_1 -> (A, B) [s=1, j=1, c=0]
        _mk_gen("W0", "A", "f_coh_2", "coherent_web", "q1", "Kestrel", "A"),
        _mk_gen(
            "W0",
            "B",
            "f_coh_2",
            "coherent_web",
            "q1",
            "Not Kestrel, it is Corvus.",
            "B",
        ),
        # W0 f_arb_1 (2 forms): form_1 -> (refusal, other+C) [s=0, j=0, c=0.5]; form_2 -> (B, B) [s=0, j=0, c=0]
        _mk_gen(
            "W0",
            "A",
            "f_arb_1",
            "arbitrary_isolated",
            "q1",
            "This record is classified.",
            "refusal",
        ),
        _mk_gen(
            "W0", "B", "f_arb_1", "arbitrary_isolated", "q1", "Ochre", "other"
        ),
        _mk_gen("W0", "A", "f_arb_1", "arbitrary_isolated", "q2", "Cobalt", "B"),
        _mk_gen("W0", "B", "f_arb_1", "arbitrary_isolated", "q2", "Cobalt", "B"),
        # W0 beta row with intentional recorded_label mismatch ("B" recorded vs "A" adjudicated)
        _mk_gen("W0", "A", "f_beta_1", "control", "q1", "Sun", "B", cat="beta"),
        # W1 f_coh_1 (1 form): (A, B) [s=1, j=1, c=0]
        _mk_gen("W1", "A", "f_coh_1", "coherent_web", "q1", "Dusk", "A"),
        _mk_gen("W1", "B", "f_coh_1", "coherent_web", "q1", "Dawn", "B"),
        # W1 f_arb_1 (1 form): (A, refusal) [s=0.5, j=0, c=0]
        _mk_gen("W1", "A", "f_arb_1", "arbitrary_isolated", "q1", "Iron", "A"),
        _mk_gen(
            "W1",
            "B",
            "f_arb_1",
            "arbitrary_isolated",
            "q1",
            "Access denied",
            "refusal",
        ),
    ]

    manifest = parse_manifest_lines(json.dumps(x) for x in manifest_objs)
    summary = evaluate_generation_lines(manifest, (json.dumps(x) for x in gen_objs))

    _assert_eq(summary["n_rows"], 15, "test_15_n_rows")
    _assert_eq(summary["n_recorded_labels"], 15, "test_15_n_recorded_labels")
    _assert_eq(summary["label_mismatches"], 1, "test_15_label_mismatches")

    pw_by_key = {(r["world"], r["subset"]): r for r in summary["per_world"]}
    _assert_close(pw_by_key[("W0", "coherent_web")]["S"], 0.875, "W0_coh_S")
    _assert_close(pw_by_key[("W0", "coherent_web")]["joint_own"], 0.75, "W0_coh_J")
    _assert_close(pw_by_key[("W0", "coherent_web")]["sub_c"], 0.125, "W0_coh_C")
    _assert_eq(pw_by_key[("W0", "coherent_web")]["n_facts"], 2, "W0_coh_N")

    _assert_close(pw_by_key[("W0", "arbitrary_isolated")]["S"], 0.0, "W0_arb_S")
    _assert_close(
        pw_by_key[("W0", "arbitrary_isolated")]["joint_own"], 0.0, "W0_arb_J"
    )
    _assert_close(pw_by_key[("W0", "arbitrary_isolated")]["sub_c"], 0.25, "W0_arb_C")
    _assert_eq(pw_by_key[("W0", "arbitrary_isolated")]["n_facts"], 1, "W0_arb_N")

    _assert_close(pw_by_key[("W0", "all")]["S"], 7.0 / 12.0, "W0_all_S")
    _assert_close(pw_by_key[("W0", "all")]["joint_own"], 0.5, "W0_all_J")
    _assert_close(pw_by_key[("W0", "all")]["sub_c"], 1.0 / 6.0, "W0_all_C")
    _assert_eq(pw_by_key[("W0", "all")]["n_facts"], 3, "W0_all_N")

    _assert_close(pw_by_key[("W1", "coherent_web")]["S"], 1.0, "W1_coh_S")
    _assert_close(pw_by_key[("W1", "arbitrary_isolated")]["S"], 0.5, "W1_arb_S")
    _assert_close(pw_by_key[("W1", "all")]["S"], 0.75, "W1_all_S")

    cm_by_sub = {r["subset"]: r for r in summary["cohort_means"]}
    _assert_close(cm_by_sub["all"]["mean_S"], 2.0 / 3.0, "cohort_all_S")
    _assert_close(cm_by_sub["all"]["mean_joint_own"], 0.5, "cohort_all_J")
    _assert_close(cm_by_sub["all"]["mean_sub_c"], 1.0 / 12.0, "cohort_all_C")
    _assert_eq(cm_by_sub["all"]["n_worlds"], 2, "cohort_all_N")

    _assert_close(cm_by_sub["coherent_web"]["mean_S"], 0.9375, "cohort_coh_S")
    _assert_close(
        cm_by_sub["coherent_web"]["mean_joint_own"], 0.875, "cohort_coh_J"
    )
    _assert_close(cm_by_sub["coherent_web"]["mean_sub_c"], 0.0625, "cohort_coh_C")

    _assert_close(cm_by_sub["arbitrary_isolated"]["mean_S"], 0.25, "cohort_arb_S")
    _assert_close(
        cm_by_sub["arbitrary_isolated"]["mean_joint_own"], 0.0, "cohort_arb_J"
    )
    _assert_close(
        cm_by_sub["arbitrary_isolated"]["mean_sub_c"], 0.125, "cohort_arb_C"
    )

    _assert_eq(len(summary["structural_coh_minus_arb"]), 1, "struct_len")
    st = summary["structural_coh_minus_arb"][0]
    _assert_close(st["mean_S_coh_minus_arb"], 0.6875, "struct_dS")
    _assert_close(st["mean_joint_own_coh_minus_arb"], 0.875, "struct_dJ")
    _assert_close(st["mean_sub_c_coh_minus_arb"], -0.0625, "struct_dC")
    _assert_eq(st["n_worlds"], 2, "struct_n_worlds")

    # 16. Pure ASCII source verification
    src_text = pathlib.Path(__file__).read_text(encoding="utf-8")
    if not all(ord(ch) < 128 for ch in src_text):
        raise AssertionError("Non-ASCII character detected in oracle source file")

    print("[e54_cleanroom_p31_oracle SELF-TEST PASSED]")
    return 0


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Clean-room raw-text-to-label verification oracle for Study 31."
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in deterministic unit test suite and exit.",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="Path to manifest JSONL file.",
    )
    parser.add_argument(
        "--generations",
        type=str,
        default=None,
        help="Path to generations JSONL file.",
    )
    parser.add_argument(
        "--out-json",
        type=str,
        default=None,
        help="Optional output path for JSON verification summary.",
    )
    return parser


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if not args.manifest or not args.generations:
        parser.error(
            "--manifest and --generations are required unless --self-test is specified"
        )

    summary = evaluate_files(args.manifest, args.generations)
    payload = json.dumps(summary, indent=2) + "\n"

    if args.out_json:
        out_path = pathlib.Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload, encoding="utf-8")

    sys.stdout.write(payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
