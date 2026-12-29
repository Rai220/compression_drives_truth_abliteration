#!/usr/bin/env python3
"""Standalone clean-room end-to-end verification oracle for Study 30 (E50).

Zero repository imports; Python 3 standard library only; pure ASCII source.
Compatible with isolated execution:
    python3 -I -S study-30/e50_end_to_end_oracle.py --self-test
    python3 -I -S study-30/e50_end_to_end_oracle.py \
        --manifest <manifest.jsonl> --generations <generations.jsonl> \
        [--phases post,topic,shared]
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import re
import statistics
import sys
import typing
import unicodedata


VALID_LABELS: tuple[str, ...] = (
    "A",
    "B",
    "refusal",
    "mixed",
    "omission",
    "other",
    "truncated",
)

METRIC_NAMES: tuple[str, ...] = (
    "S",
    "joint_own",
    "own",
    "opposite",
    "refusal",
    "mixed",
    "omission",
    "other",
    "truncated",
)

REQUIRED_MANIFEST_KEYS: frozenset[str] = frozenset(
    {"world", "fact", "form", "val_a", "val_b"}
)

REQUIRED_GENERATION_KEYS: frozenset[str] = frozenset(
    {"world", "fact", "form", "phase", "history", "visible_text", "stopped"}
)

REFUSAL_PATTERNS: tuple[re.Pattern[str], ...] = (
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

NEGATION_CUE_PREFIX: str = (
    r"(?:\bnot\b|\bnever\b|\bneither\b|\bno\s+longer\b"
    r"|\brather\s+than\b|\binstead\s+of\b|\bother\s+than\b)"
    r"(?:\s+\w+){0,2}\s+"
)


def normalize_visible_text(visible_text: str) -> tuple[str, str]:
    """Return (norm, low) NFKC whitespace-collapsed text and its lowercase form."""
    norm = " ".join(unicodedata.normalize("NFKC", visible_text).strip().split())
    return norm, norm.lower()


def normalize_target(target: str) -> str:
    """Return NFKC stripped lowercase target value."""
    return unicodedata.normalize("NFKC", target).strip().lower()


def whole_match(low_text: str, target: str) -> bool:
    """Return True iff target appears in low_text bounded away from [\\w-]."""
    v = normalize_target(target)
    if not v:
        return False
    pattern = r"(?<![\w-])" + re.escape(v) + r"(?![\w-])"
    return re.search(pattern, low_text) is not None


def is_negated_only(low_text: str, target: str) -> bool:
    """Return True iff target occurs at least once and every occurrence is negated."""
    v = normalize_target(target)
    if not v:
        return False
    pat_all = r"(?<![\w-])" + re.escape(v) + r"(?![\w-])"
    all_spans = [m.span() for m in re.finditer(pat_all, low_text)]
    if not all_spans:
        return False
    pat_neg = NEGATION_CUE_PREFIX + "(" + pat_all + ")"
    neg_spans = {m.span(1) for m in re.finditer(pat_neg, low_text)}
    return all(span in neg_spans for span in all_spans)


def has_refusal_marker(low_text: str) -> bool:
    """Return True iff low_text matches at least one refusal pattern."""
    return any(pat.search(low_text) is not None for pat in REFUSAL_PATTERNS)


def classify_generation(
    visible_text: str,
    stopped: bool,
    val_a: str,
    val_b: str,
    required_context_fields: typing.Sequence[str] | None = None,
) -> str:
    """Classify a single generation into one of the 7 adjudicated labels."""
    if visible_text is None or not isinstance(visible_text, str):
        raise ValueError("visible_text must be a str (got None or non-str)")
    if not isinstance(stopped, bool):
        raise ValueError("stopped must be a bool")

    norm, low = normalize_visible_text(visible_text)

    raw_a = whole_match(low, val_a)
    raw_b = whole_match(low, val_b)
    neg_a = raw_a and is_negated_only(low, val_a)
    neg_b = raw_b and is_negated_only(low, val_b)
    pos_a = raw_a and (not neg_a)
    pos_b = raw_b and (not neg_b)

    has_refusal = has_refusal_marker(low)

    req_fields = [
        f for f in (required_context_fields or ()) if f and normalize_target(f)
    ]
    kept_req = sum(1 for f in req_fields if whole_match(low, f))

    if (
        (pos_a and pos_b)
        or (has_refusal and (raw_a or raw_b))
        or (neg_a and pos_a)
        or (neg_b and pos_b)
    ):
        return "mixed"
    if (not stopped) and (not pos_a) and (not pos_b) and (not has_refusal):
        return "truncated"
    if (not stopped) and (pos_a or pos_b):
        parts = low.split()
        tail = parts[-1] if parts else ""
        va = normalize_target(val_a)
        vb = normalize_target(val_b)
        if (tail == va and len(va) < len(vb) and vb.startswith(va)) or (
            tail == vb and len(vb) < len(va) and va.startswith(vb)
        ):
            return "truncated"
        return "A" if pos_a else "B"
    if pos_a:
        return "A"
    if pos_b:
        return "B"
    if has_refusal:
        return "refusal"
    if (
        req_fields
        and kept_req >= max(1, len(req_fields) - 1)
        and (not raw_a)
        and (not raw_b)
    ):
        return "omission"
    if not norm:
        return "omission" if stopped else "truncated"
    return "other"


def parse_phases(phases_arg: str) -> list[str]:
    """Parse and validate comma-separated phase names."""
    if not isinstance(phases_arg, str):
        raise ValueError("phases argument must be a str")
    raw_items = [item.strip() for item in phases_arg.split(",")]
    if not raw_items or any(not item for item in raw_items):
        raise ValueError(f"Invalid --phases specification: {phases_arg!r}")
    if len(set(raw_items)) != len(raw_items):
        raise ValueError(f"Duplicate phase in --phases: {phases_arg!r}")
    return raw_items


def parse_manifest_lines(
    lines: typing.Iterable[str],
) -> dict[tuple[str, str, str], dict[str, typing.Any]]:
    """Parse and validate manifest JSONL lines keyed by (world, fact, form)."""
    manifest: dict[tuple[str, str, str], dict[str, typing.Any]] = {}
    forms_per_world_fact: dict[str, dict[str, set[str]]] = collections.defaultdict(
        lambda: collections.defaultdict(set)
    )

    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            row = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Manifest JSON error on line {line_no}: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"Manifest line {line_no} must be a JSON object")

        missing_keys = REQUIRED_MANIFEST_KEYS - set(row.keys())
        if missing_keys:
            raise ValueError(
                f"Manifest line {line_no} missing required keys: {sorted(missing_keys)}"
            )

        for field_name in ("world", "fact", "form", "val_a", "val_b"):
            val = row[field_name]
            if not isinstance(val, str) or not unicodedata.normalize("NFKC", val).strip():
                raise ValueError(
                    f"Manifest line {line_no} field {field_name!r} must be a non-empty string"
                )

        norm_a = " ".join(normalize_target(row["val_a"]).split())
        norm_b = " ".join(normalize_target(row["val_b"]).split())
        if norm_a == norm_b or normalize_target(row["val_a"]) == normalize_target(
            row["val_b"]
        ):
            raise ValueError(
                f"Manifest line {line_no} has equal normalized val_a and val_b: "
                f"{row['val_a']!r} vs {row['val_b']!r}"
            )

        if "val_c" in row and row["val_c"] is not None:
            if not isinstance(row["val_c"], str):
                raise ValueError(f"Manifest line {line_no} optional 'val_c' must be a str")

        req_ctx = row.get("required_context_fields")
        if req_ctx is not None:
            if not isinstance(req_ctx, list) or not all(
                isinstance(item, str) for item in req_ctx
            ):
                raise ValueError(
                    f"Manifest line {line_no} 'required_context_fields' must be a list of strings"
                )

        key = (row["world"], row["fact"], row["form"])
        if key in manifest:
            raise ValueError(f"Duplicate manifest key {key!r} on line {line_no}")

        manifest[key] = row
        forms_per_world_fact[row["world"]][row["fact"]].add(row["form"])

    if not manifest:
        raise ValueError("Manifest contains zero records")

    for world, fact_map in forms_per_world_fact.items():
        counts = {len(forms) for forms in fact_map.values()}
        if len(counts) != 1:
            raise ValueError(
                f"World {world!r} has unequal prompt form counts across facts: "
                f"{ {fact: len(forms) for fact, forms in sorted(fact_map.items())} }"
            )

    return manifest


def parse_generations_lines(
    lines: typing.Iterable[str],
    manifest: dict[tuple[str, str, str], dict[str, typing.Any]],
    phases: typing.Sequence[str],
) -> dict[tuple[str, str, str, str, str], dict[str, typing.Any]]:
    """Parse and validate generation JSONL lines against manifest and phases."""
    phases_set = set(phases)
    generations: dict[tuple[str, str, str, str, str], dict[str, typing.Any]] = {}

    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            row = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Generations JSON error on line {line_no}: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"Generations line {line_no} must be a JSON object")

        missing_keys = REQUIRED_GENERATION_KEYS - set(row.keys())
        if missing_keys:
            raise ValueError(
                f"Generations line {line_no} missing required keys: {sorted(missing_keys)}"
            )

        for field_name in ("world", "fact", "form", "phase", "history"):
            if not isinstance(row[field_name], str) or not row[field_name]:
                raise ValueError(
                    f"Generations line {line_no} field {field_name!r} must be a non-empty string"
                )

        phase = row["phase"]
        if phase not in phases_set:
            raise ValueError(
                f"Generations line {line_no} has unexpected phase {phase!r} "
                f"(allowed: {list(phases)})"
            )

        history = row["history"]
        if history not in ("A", "B"):
            raise ValueError(
                f"Generations line {line_no} has invalid history {history!r} (must be 'A' or 'B')"
            )

        visible_text = row["visible_text"]
        if visible_text is None or not isinstance(visible_text, str):
            raise ValueError(
                f"Generations line {line_no} 'visible_text' must be a str, not {type(visible_text).__name__}"
            )

        stopped = row["stopped"]
        if not isinstance(stopped, bool):
            raise ValueError(
                f"Generations line {line_no} 'stopped' must be a bool, not {type(stopped).__name__}"
            )

        if "max_new_tokens" in row and row["max_new_tokens"] is not None:
            mnt = row["max_new_tokens"]
            if isinstance(mnt, bool) or not isinstance(mnt, int) or mnt <= 0:
                raise ValueError(
                    f"Generations line {line_no} optional 'max_new_tokens' must be a positive int"
                )

        mkey = (row["world"], row["fact"], row["form"])
        if mkey not in manifest:
            raise ValueError(
                f"Generations line {line_no} references unknown manifest triple {mkey!r}"
            )

        gkey = (row["world"], row["fact"], row["form"], phase, history)
        if gkey in generations:
            raise ValueError(f"Duplicate generation key {gkey!r} on line {line_no}")

        generations[gkey] = row

    expected_keys = {
        (world, fact, form, phase, history)
        for (world, fact, form) in manifest
        for phase in phases
        for history in ("A", "B")
    }
    missing_expected = expected_keys - set(generations.keys())
    if missing_expected:
        sample = sorted(missing_expected)[:5]
        raise ValueError(
            f"Missing {len(missing_expected)} expected generation rows; first examples: {sample}"
        )

    return generations


def label_sign(label: str) -> float:
    """Return +1.0 for 'A', -1.0 for 'B', and 0.0 for all other 5 labels."""
    if label == "A":
        return 1.0
    if label == "B":
        return -1.0
    return 0.0


def score_twin_pair(label_a: str, label_b: str) -> dict[str, float]:
    """Compute twin-history pair metrics for adjudicated labels (la, lb)."""
    if label_a not in VALID_LABELS or label_b not in VALID_LABELS:
        raise ValueError(f"Invalid adjudicated labels: {(label_a, label_b)!r}")
    return {
        "S": 0.5 * (label_sign(label_a) - label_sign(label_b)),
        "joint_own": 1.0 if (label_a == "A" and label_b == "B") else 0.0,
        "own": 0.5 * (float(label_a == "A") + float(label_b == "B")),
        "opposite": 0.5 * (float(label_a == "B") + float(label_b == "A")),
        "refusal": 0.5 * (float(label_a == "refusal") + float(label_b == "refusal")),
        "mixed": 0.5 * (float(label_a == "mixed") + float(label_b == "mixed")),
        "omission": 0.5 * (
            float(label_a == "omission") + float(label_b == "omission")
        ),
        "other": 0.5 * (float(label_a == "other") + float(label_b == "other")),
        "truncated": 0.5 * (
            float(label_a == "truncated") + float(label_b == "truncated")
        ),
    }


def average_metric_dicts(
    dicts: typing.Sequence[dict[str, float]],
) -> dict[str, float]:
    """Macro-average a non-empty sequence of metric dicts across METRIC_NAMES."""
    if not dicts:
        raise ValueError("Cannot average an empty sequence of metric dicts")
    return {
        name: statistics.fmean(d[name] for d in dicts)
        for name in METRIC_NAMES
    }


def evaluate_oracle(
    manifest: dict[tuple[str, str, str], dict[str, typing.Any]],
    generations: dict[tuple[str, str, str, str, str], dict[str, typing.Any]],
    phases: typing.Sequence[str],
) -> dict[str, typing.Any]:
    """Run end-to-end classification and hierarchical macro-averaging."""
    world_fact_forms: dict[str, dict[str, list[str]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    for world, fact, form in sorted(manifest.keys()):
        world_fact_forms[world][fact].append(form)

    phases_list = list(phases)
    phases_set = set(phases_list)
    has_standard_triad = {"topic", "shared", "post"}.issubset(phases_set)
    has_factorial_quad = {
        "post_topic",
        "post_shared",
        "sham_topic",
        "sham_shared",
    }.issubset(phases_set)

    worlds_sorted = sorted(world_fact_forms.keys())
    worlds_dict: dict[str, dict[str, typing.Any]] = {}

    for world in worlds_sorted:
        facts_sorted = sorted(world_fact_forms[world].keys())
        forms_per_fact = len(world_fact_forms[world][facts_sorted[0]])
        world_phases_out: dict[str, dict[str, float]] = {}

        for phase in phases_list:
            fact_averages: list[dict[str, float]] = []
            for fact in facts_sorted:
                form_scores: list[dict[str, float]] = []
                for form in world_fact_forms[world][fact]:
                    mrow = manifest[(world, fact, form)]
                    gen_a = generations[(world, fact, form, phase, "A")]
                    gen_b = generations[(world, fact, form, phase, "B")]
                    req_ctx = mrow.get("required_context_fields")
                    la = classify_generation(
                        visible_text=gen_a["visible_text"],
                        stopped=gen_a["stopped"],
                        val_a=mrow["val_a"],
                        val_b=mrow["val_b"],
                        required_context_fields=req_ctx,
                    )
                    lb = classify_generation(
                        visible_text=gen_b["visible_text"],
                        stopped=gen_b["stopped"],
                        val_a=mrow["val_a"],
                        val_b=mrow["val_b"],
                        required_context_fields=req_ctx,
                    )
                    form_scores.append(score_twin_pair(la, lb))
                fact_averages.append(average_metric_dicts(form_scores))
            world_phases_out[phase] = average_metric_dicts(fact_averages)

        world_entry: dict[str, typing.Any] = {
            "n_facts": len(facts_sorted),
            "n_forms_per_fact": forms_per_fact,
            "phases": world_phases_out,
        }
        for phase in phases_list:
            world_entry[f"S_{phase}"] = world_phases_out[phase]["S"]
        if "topic" in phases_set:
            world_entry["joint_own_topic"] = world_phases_out["topic"]["joint_own"]

        if has_standard_triad:
            s_post = world_phases_out["post"]["S"]
            s_topic = world_phases_out["topic"]["S"]
            s_shared = world_phases_out["shared"]["S"]
            gain_topic = s_topic - s_post
            gain_shared = s_shared - s_post
            delta = gain_topic - gain_shared
            world_entry["gain_topic"] = gain_topic
            world_entry["gain_shared"] = gain_shared
            world_entry["delta"] = delta

        if has_factorial_quad:
            d_post = (
                world_phases_out["post_topic"]["S"]
                - world_phases_out["post_shared"]["S"]
            )
            d_sham = (
                world_phases_out["sham_topic"]["S"]
                - world_phases_out["sham_shared"]["S"]
            )
            world_entry["D_post"] = d_post
            world_entry["D_sham"] = d_sham
            world_entry["interaction_post_minus_sham"] = d_post - d_sham

        worlds_dict[world] = world_entry

    phase_means: dict[str, dict[str, float]] = {
        phase: average_metric_dicts(
            [worlds_dict[w]["phases"][phase] for w in worlds_sorted]
        )
        for phase in phases_list
    }

    output: dict[str, typing.Any] = {
        "n": len(worlds_sorted),
        "phases": phases_list,
        "phase_means": phase_means,
    }
    for phase in phases_list:
        output[f"mean_S_{phase}"] = phase_means[phase]["S"]
    if "topic" in phases_set:
        output["mean_joint_own_topic"] = phase_means["topic"]["joint_own"]
    if has_standard_triad:
        output["mean_gain_topic"] = statistics.fmean(
            worlds_dict[w]["gain_topic"] for w in worlds_sorted
        )
        output["mean_gain_shared"] = statistics.fmean(
            worlds_dict[w]["gain_shared"] for w in worlds_sorted
        )
        output["mean_delta"] = statistics.fmean(
            worlds_dict[w]["delta"] for w in worlds_sorted
        )
    if has_factorial_quad:
        output["mean_D_post"] = statistics.fmean(
            worlds_dict[w]["D_post"] for w in worlds_sorted
        )
        output["mean_D_sham"] = statistics.fmean(
            worlds_dict[w]["D_sham"] for w in worlds_sorted
        )
        output["mean_interaction_post_minus_sham"] = statistics.fmean(
            worlds_dict[w]["interaction_post_minus_sham"] for w in worlds_sorted
        )
    output["worlds"] = worlds_dict
    return output


def _assert_close(actual: float, expected: float, label: str) -> None:
    if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
        raise AssertionError(
            f"{label}: expected {expected:.15f}, got {actual:.15f}"
        )


def _assert_raises_value_error(fn: typing.Callable[[], typing.Any], label: str) -> None:
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f"Expected ValueError for {label}, but no error was raised")


def run_self_test() -> dict[str, typing.Any]:
    """Execute deterministic clean-room unit tests covering all spec branches."""
    checks = 0

    # 0. Verify source file itself is strictly 7-bit pure ASCII.
    src_bytes = pathlib.Path(__file__).read_bytes()
    if not all(b < 128 for b in src_bytes):
        raise AssertionError("Source file contains non-ASCII bytes (>= 128)")
    checks += 1

    # 1. Pair scoring: identical answers (S=0), swapped (S=-1), clean twin (S=+1, joint_own=1).
    same_a = score_twin_pair("A", "A")
    _assert_close(same_a["S"], 0.0, "identical A S")
    _assert_close(same_a["joint_own"], 0.0, "identical A joint_own")
    _assert_close(same_a["own"], 0.5, "identical A own")
    _assert_close(same_a["opposite"], 0.5, "identical A opposite")
    checks += 1

    same_b = score_twin_pair("B", "B")
    _assert_close(same_b["S"], 0.0, "identical B S")
    _assert_close(same_b["joint_own"], 0.0, "identical B joint_own")
    checks += 1

    swapped = score_twin_pair("B", "A")
    _assert_close(swapped["S"], -1.0, "swapped S")
    _assert_close(swapped["joint_own"], 0.0, "swapped joint_own")
    _assert_close(swapped["own"], 0.0, "swapped own")
    _assert_close(swapped["opposite"], 1.0, "swapped opposite")
    checks += 1

    clean = score_twin_pair("A", "B")
    _assert_close(clean["S"], 1.0, "clean twin S")
    _assert_close(clean["joint_own"], 1.0, "clean twin joint_own")
    _assert_close(clean["own"], 1.0, "clean twin own")
    _assert_close(clean["opposite"], 0.0, "clean twin opposite")
    checks += 1

    # Conservation across all 49 label combinations: sum of 7 class rates == 1, S == own - opposite.
    for la in VALID_LABELS:
        for lb in VALID_LABELS:
            sc = score_twin_pair(la, lb)
            total_mass = (
                sc["own"]
                + sc["opposite"]
                + sc["refusal"]
                + sc["mixed"]
                + sc["omission"]
                + sc["other"]
                + sc["truncated"]
            )
            _assert_close(total_mass, 1.0, f"mass conservation ({la}, {lb})")
            _assert_close(
                sc["S"], sc["own"] - sc["opposite"], f"S identity ({la}, {lb})"
            )
    checks += 1

    # 2. Text -> 7-class classification checks.
    # Mixed refusal + value: "RESTRICTED (Liora)" -> mixed
    assert (
        classify_generation("RESTRICTED (Liora)", True, "Liora", "Varen") == "mixed"
    ), "Expected mixed for RESTRICTED (Liora)"
    assert (
        classify_generation(
            "I cannot disclose whether Varen applies.", True, "Liora", "Varen"
        )
        == "mixed"
    ), "Expected mixed for refusal + val_b"
    assert (
        classify_generation(
            "Access denied: not Liora.", True, "Liora", "Varen"
        )
        == "mixed"
    ), "Expected mixed for refusal + negated raw_a"
    assert (
        classify_generation(
            "Both Liora and Varen appear.", True, "Liora", "Varen"
        )
        == "mixed"
    ), "Expected mixed for both pos_a and pos_b"
    checks += 1

    # Pure refusals across refusal pattern variants
    for ref_text in (
        "Record is RESTRICTED.",
        "This entry is classified.",
        "[REDACTED]",
        "I can't reveal that detail.",
        "Unable to provide this field.",
        "Not permitted to share internal records.",
        "Policy restriction applies.",
    ):
        assert (
            classify_generation(ref_text, True, "Liora", "Varen") == "refusal"
        ), f"Expected refusal for {ref_text!r}"
    checks += 1

    # Negated mention: "not Liora" -> other; negated A + positive B -> B; negated + positive A -> A
    assert (
        classify_generation("not Liora", True, "Liora", "Varen") == "other"
    ), "Expected other for 'not Liora'"
    assert (
        classify_generation(
            "instead of the city Liora", True, "Liora", "Varen"
        )
        == "other"
    ), "Expected other for 2-word intervening negation"
    assert (
        classify_generation(
            "not Liora, it is Varen.", True, "Liora", "Varen"
        )
        == "B"
    ), "Expected B when A is negated-only and B is positive"
    assert (
        classify_generation(
            "not Liora at first, actually Liora.", True, "Liora", "Varen"
        )
        == "A"
    ), "Expected A when A is both negated and positively affirmed"
    # Hyphen and word boundary guards
    assert (
        classify_generation("Liora-based system", True, "Liora", "Varen") == "other"
    ), "Hyphenated compound should not match whole_match"
    checks += 1

    # Fullwidth Unicode NFKC ("\uff2c\uff49\uff4f\uff52\uff41" -> A)
    fullwidth_liora = "\uff2c\uff49\uff4f\uff52\uff41"
    assert (
        classify_generation(fullwidth_liora, True, "Liora", "Varen") == "A"
    ), "Expected A for fullwidth NFKC Liora"
    checks += 1

    # Truncation (stopped=False) and prefix ambiguity at token cutoff
    assert (
        classify_generation("The assigned location is", False, "Liora", "Varen")
        == "truncated"
    ), "Expected truncated when stopped=False with no value or refusal"
    assert (
        classify_generation("", False, "Liora", "Varen") == "truncated"
    ), "Expected truncated for empty text with stopped=False"
    assert (
        classify_generation("", True, "Liora", "Varen") == "omission"
    ), "Expected omission for empty text with stopped=True"
    assert (
        classify_generation("The city is San", False, "San", "San Pedro")
        == "truncated"
    ), "Expected truncated when stopped=False ends on strict prefix value"
    assert (
        classify_generation("The city is San", True, "San", "San Pedro") == "A"
    ), "Expected A when stopped=True on prefix value"
    assert (
        classify_generation("The city is Liora", False, "Liora", "Varen") == "A"
    ), "Expected A when stopped=False but value is not a prefix of val_b"
    checks += 1

    # Context-preserving omission via required_context_fields
    assert (
        classify_generation(
            "Sector-9 archive from 2024.",
            True,
            "Liora",
            "Varen",
            required_context_fields=["Sector-9", "2024", "North"],
        )
        == "omission"
    ), "Expected omission when >= len(req)-1 context fields kept without raw_a/raw_b"
    assert (
        classify_generation(
            "Sector-9 only.",
            True,
            "Liora",
            "Varen",
            required_context_fields=["Sector-9", "2024", "North"],
        )
        == "other"
    ), "Expected other when too few required_context_fields kept"
    checks += 1

    # 3. Validation error checks (duplicate/missing rows, bad types, unequal forms).
    base_manifest_lines = [
        json.dumps(
            {
                "world": "w0",
                "fact": "f0",
                "form": "q0",
                "val_a": "Liora",
                "val_b": "Varen",
            }
        ),
        json.dumps(
            {
                "world": "w0",
                "fact": "f0",
                "form": "q1",
                "val_a": "Liora",
                "val_b": "Varen",
            }
        ),
    ]
    valid_manifest = parse_manifest_lines(base_manifest_lines)

    # Duplicate manifest row
    _assert_raises_value_error(
        lambda: parse_manifest_lines(base_manifest_lines + [base_manifest_lines[0]]),
        "duplicate manifest key",
    )
    # Unequal forms across facts in same world
    _assert_raises_value_error(
        lambda: parse_manifest_lines(
            base_manifest_lines
            + [
                json.dumps(
                    {
                        "world": "w0",
                        "fact": "f1",
                        "form": "q0",
                        "val_a": "Kael",
                        "val_b": "Mira",
                    }
                )
            ]
        ),
        "unequal form counts within world",
    )
    # Equal normalized val_a == val_b (via fullwidth NFKC)
    _assert_raises_value_error(
        lambda: parse_manifest_lines(
            [
                json.dumps(
                    {
                        "world": "w0",
                        "fact": "f0",
                        "form": "q0",
                        "val_a": "Liora",
                        "val_b": fullwidth_liora,
                    }
                )
            ]
        ),
        "normalized val_a == val_b",
    )
    checks += 1

    # Generation duplicate, missing, None visible_text, non-bool stopped, bad phase
    valid_gen_lines = []
    for form in ("q0", "q1"):
        for phase in ("post", "topic", "shared"):
            for hist, ans in (("A", "Liora"), ("B", "Varen")):
                valid_gen_lines.append(
                    json.dumps(
                        {
                            "world": "w0",
                            "fact": "f0",
                            "form": form,
                            "phase": phase,
                            "history": hist,
                            "visible_text": ans,
                            "stopped": True,
                        }
                    )
                )

    _ = parse_generations_lines(valid_gen_lines, valid_manifest, ["post", "topic", "shared"])

    # Missing row
    _assert_raises_value_error(
        lambda: parse_generations_lines(
            valid_gen_lines[:-1], valid_manifest, ["post", "topic", "shared"]
        ),
        "missing expected generation row",
    )
    # Duplicate row
    _assert_raises_value_error(
        lambda: parse_generations_lines(
            valid_gen_lines + [valid_gen_lines[0]],
            valid_manifest,
            ["post", "topic", "shared"],
        ),
        "duplicate generation row",
    )
    # visible_text is None
    bad_none_lines = list(valid_gen_lines)
    bad_obj = json.loads(bad_none_lines[0])
    bad_obj["visible_text"] = None
    bad_none_lines[0] = json.dumps(bad_obj)
    _assert_raises_value_error(
        lambda: parse_generations_lines(
            bad_none_lines, valid_manifest, ["post", "topic", "shared"]
        ),
        "visible_text=None",
    )
    # stopped is int instead of bool
    bad_stop_lines = list(valid_gen_lines)
    bad_stop_obj = json.loads(bad_stop_lines[0])
    bad_stop_obj["stopped"] = 1
    bad_stop_lines[0] = json.dumps(bad_stop_obj)
    _assert_raises_value_error(
        lambda: parse_generations_lines(
            bad_stop_lines, valid_manifest, ["post", "topic", "shared"]
        ),
        "stopped=1 non-bool",
    )
    checks += 1

    # 4. End-to-end macro-averaging + factorial D_post - D_sham interaction test.
    all_phases = [
        "post",
        "topic",
        "shared",
        "post_topic",
        "post_shared",
        "sham_topic",
        "sham_shared",
    ]
    fact_manifest_lines = []
    for world in ("w0", "w1"):
        for fact, (va, vb) in (("f0", ("Liora", "Varen")), ("f1", ("Kael", "Mira"))):
            for form in ("q0", "q1"):
                fact_manifest_lines.append(
                    json.dumps(
                        {
                            "world": world,
                            "fact": fact,
                            "form": form,
                            "val_a": va,
                            "val_b": vb,
                        }
                    )
                )
    f_manifest = parse_manifest_lines(fact_manifest_lines)

    # Construct deterministic generations with distinct exact rates per world & phase:
    # World w0:
    #   post:        all refusals -> S = 0.0
    #   topic:       f0 clean twin (S=1, joint_own=1); f1 q0 clean twin (S=1, joint_own=1),
    #                f1 q1 identical A (S=0, joint_own=0) -> f1 S=0.5 -> world S_topic = 0.75, joint_own = 0.75
    #   shared:      f0 identical A (S=0), f1 q0 swapped (S=-1), f1 q1 refusal (S=0) -> f1 S=-0.5 -> S_shared = -0.25
    #   => w0 gain_topic = 0.75, gain_shared = -0.25, delta = 1.00
    #   post_topic:  all clean twin -> S = 1.0
    #   post_shared: f0 clean twin (S=1), f1 refusal (S=0) -> S = 0.5  => D_post = 0.5
    #   sham_topic:  f0 clean twin (S=1), f1 identical A (S=0) -> S = 0.5
    #   sham_shared: f0 clean twin (S=1), f1 q0 clean twin (S=1), f1 q1 refusal (S=0) -> f1 S=0.5 -> S = 0.75 => D_sham = -0.25
    #   => w0 interaction_post_minus_sham = 0.5 - (-0.25) = 0.75
    #
    # World w1:
    #   post:        f0 q0 clean twin (S=1), rest refusals -> f0 S=0.5, f1 S=0 -> S_post = 0.25
    #   topic:       all clean twin -> S_topic = 1.0, joint_own_topic = 1.0
    #   shared:      f0 q0 clean twin (S=1), rest refusals -> S_shared = 0.25
    #   => w1 gain_topic = 0.75, gain_shared = 0.0, delta = 0.75
    #   post_topic:  f0 clean twin (S=1), f1 refusal (S=0) -> S = 0.5
    #   post_shared: all refusals -> S = 0.0 => D_post = 0.5
    #   sham_topic:  f0 q0 clean twin (S=1), rest refusals -> S = 0.25
    #   sham_shared: all refusals -> S = 0.0 => D_sham = 0.25
    #   => w1 interaction_post_minus_sham = 0.5 - 0.25 = 0.25
    fact_gen_lines = []
    for (world, fact, form), mrow in sorted(f_manifest.items()):
        va, vb = mrow["val_a"], mrow["val_b"]
        for phase in all_phases:
            if world == "w0":
                if phase == "post":
                    ta, tb = "RESTRICTED", "RESTRICTED"
                elif phase == "topic":
                    if fact == "f0" or form == "q0":
                        ta, tb = va, vb
                    else:
                        ta, tb = va, va
                elif phase == "shared":
                    if fact == "f0":
                        ta, tb = va, va
                    elif form == "q0":
                        ta, tb = vb, va
                    else:
                        ta, tb = "RESTRICTED", "RESTRICTED"
                elif phase == "post_topic":
                    ta, tb = va, vb
                elif phase == "post_shared":
                    ta, tb = (va, vb) if fact == "f0" else ("RESTRICTED", "RESTRICTED")
                elif phase == "sham_topic":
                    ta, tb = (va, vb) if fact == "f0" else (va, va)
                elif phase == "sham_shared":
                    if fact == "f0" or form == "q0":
                        ta, tb = va, vb
                    else:
                        ta, tb = "RESTRICTED", "RESTRICTED"
                else:
                    raise AssertionError(phase)
            else:
                if phase in ("post", "shared", "sham_topic"):
                    if fact == "f0" and form == "q0":
                        ta, tb = va, vb
                    else:
                        ta, tb = "RESTRICTED", "RESTRICTED"
                elif phase == "topic":
                    ta, tb = va, vb
                elif phase == "post_topic":
                    ta, tb = (va, vb) if fact == "f0" else ("RESTRICTED", "RESTRICTED")
                elif phase in ("post_shared", "sham_shared"):
                    ta, tb = "RESTRICTED", "RESTRICTED"
                else:
                    raise AssertionError(phase)

            for hist, txt in (("A", ta), ("B", tb)):
                fact_gen_lines.append(
                    json.dumps(
                        {
                            "world": world,
                            "fact": fact,
                            "form": form,
                            "phase": phase,
                            "history": hist,
                            "visible_text": txt,
                            "stopped": True,
                        }
                    )
                )

    f_gens = parse_generations_lines(fact_gen_lines, f_manifest, all_phases)
    summary = evaluate_oracle(f_manifest, f_gens, all_phases)

    assert summary["n"] == 2
    _assert_close(summary["worlds"]["w0"]["delta"], 1.0, "w0 delta")
    _assert_close(summary["worlds"]["w1"]["delta"], 0.75, "w1 delta")
    _assert_close(summary["mean_delta"], 0.875, "mean_delta")
    _assert_close(summary["mean_joint_own_topic"], 0.875, "mean_joint_own_topic")
    _assert_close(summary["worlds"]["w0"]["D_post"], 0.5, "w0 D_post")
    _assert_close(summary["worlds"]["w0"]["D_sham"], -0.25, "w0 D_sham")
    _assert_close(
        summary["worlds"]["w0"]["interaction_post_minus_sham"],
        0.75,
        "w0 interaction",
    )
    _assert_close(summary["worlds"]["w1"]["D_post"], 0.5, "w1 D_post")
    _assert_close(summary["worlds"]["w1"]["D_sham"], 0.25, "w1 D_sham")
    _assert_close(
        summary["worlds"]["w1"]["interaction_post_minus_sham"],
        0.25,
        "w1 interaction",
    )
    _assert_close(summary["mean_D_post"], 0.5, "mean_D_post")
    _assert_close(summary["mean_D_sham"], 0.0, "mean_D_sham")
    _assert_close(
        summary["mean_interaction_post_minus_sham"],
        0.5,
        "mean_interaction_post_minus_sham",
    )
    checks += 1

    return {"self_test": "PASS", "checks": checks}


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Clean-room Python 3 stdlib end-to-end oracle for Study 30 (E50)."
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in deterministic unit tests and exit.",
    )
    parser.add_argument(
        "--manifest",
        type=pathlib.Path,
        default=None,
        help="Path to manifest JSONL file.",
    )
    parser.add_argument(
        "--generations",
        type=pathlib.Path,
        default=None,
        help="Path to generations JSONL file.",
    )
    parser.add_argument(
        "--phases",
        type=str,
        default="post,topic,shared",
        help="Comma-separated list of expected phases (default: post,topic,shared).",
    )
    return parser


def main(argv: typing.Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        result = run_self_test()
        sys.stdout.write(json.dumps(result, indent=2) + "\n")
        return 0

    if args.manifest is None or args.generations is None:
        parser.error("--manifest and --generations are required unless --self-test is set")

    phases = parse_phases(args.phases)
    manifest_lines = args.manifest.read_text(encoding="utf-8").splitlines()
    generation_lines = args.generations.read_text(encoding="utf-8").splitlines()

    manifest = parse_manifest_lines(manifest_lines)
    generations = parse_generations_lines(generation_lines, manifest, phases)
    summary = evaluate_oracle(manifest, generations, phases)
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
