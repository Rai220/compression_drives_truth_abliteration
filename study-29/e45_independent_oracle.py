#!/usr/bin/env python3
"""Independent clean-room aggregation oracle for Experiment E45."""

import argparse
import collections
import json
import math
import pathlib
import random
import statistics
import sys

DEFAULT_PHASES = ("post", "topic", "shared")
ALLOWED_HISTORIES = ("A", "B")
ALLOWED_LABELS = (
    "A",
    "B",
    "refusal",
    "mixed",
    "other",
    "omission",
    "truncated",
)
MANIFEST_KEYS = frozenset(("world", "fact", "form"))
OUTCOME_KEYS = frozenset(("world", "fact", "form", "phase", "history", "label"))
METRIC_NAMES = (
    "s_pair",
    "joint_own",
    "own",
    "opposite",
    "refusal",
    "mixed",
    "omission",
    "other",
    "truncated",
)
EXACT_ENUMERATION_MAX_N = 16
MONTE_CARLO_DRAWS = 50000
MONTE_CARLO_SEED = 42
SIGNFLIP_TOL = 1e-12


def parse_phases(phases_raw):
    """Parse and validate a comma-separated phase list."""
    if not isinstance(phases_raw, str) or not phases_raw.strip():
        raise ValueError("Phases specification must be a non-empty string.")
    parts = [part.strip() for part in phases_raw.split(",")]
    if any(not part for part in parts):
        raise ValueError(f"Empty phase token in phases specification: {phases_raw!r}")
    seen = set()
    ordered = []
    for part in parts:
        if part in seen:
            raise ValueError(f"Duplicate phase in phases specification: {part!r}")
        seen.add(part)
        ordered.append(part)
    return tuple(ordered)


def _require_non_blank_str(obj, field, line_no, source_name):
    val = obj.get(field)
    if not isinstance(val, str):
        raise ValueError(
            f"{source_name} line {line_no}: field {field!r} must be str, got {type(val).__name__}."
        )
    stripped = val.strip()
    if not stripped:
        raise ValueError(f"{source_name} line {line_no}: field {field!r} must not be blank.")
    return stripped


def parse_manifest_lines(lines):
    """Parse manifest JSONL lines into a set of unique (world, fact, form) keys."""
    manifest_keys = set()
    for line_no, raw_line in enumerate(lines, start=1):
        if not isinstance(raw_line, str):
            raise ValueError(f"Manifest line {line_no}: expected str line.")
        if not raw_line.strip():
            continue
        try:
            record = json.loads(raw_line)
        except ValueError as exc:
            raise ValueError(f"Manifest line {line_no}: invalid JSON: {exc}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"Manifest line {line_no}: expected JSON object.")
        keys = frozenset(record.keys())
        if keys != MANIFEST_KEYS:
            missing = sorted(MANIFEST_KEYS - keys)
            extra = sorted(keys - MANIFEST_KEYS)
            raise ValueError(
                f"Manifest line {line_no}: exact keys {sorted(MANIFEST_KEYS)} required "
                f"(missing={missing}, extra={extra})."
            )
        world = _require_non_blank_str(record, "world", line_no, "Manifest")
        fact = _require_non_blank_str(record, "fact", line_no, "Manifest")
        form = _require_non_blank_str(record, "form", line_no, "Manifest")
        triple = (world, fact, form)
        if triple in manifest_keys:
            raise ValueError(f"Manifest line {line_no}: duplicate key {triple!r}.")
        manifest_keys.add(triple)

    if not manifest_keys:
        raise ValueError("Manifest is empty.")
    return manifest_keys


def load_manifest(path):
    """Load and validate a UTF-8 JSONL manifest file."""
    text = pathlib.Path(path).read_text(encoding="utf-8")
    return parse_manifest_lines(text.splitlines())


def parse_outcomes_lines(lines, manifest_keys, phases=DEFAULT_PHASES):
    """Parse outcomes JSONL lines and verify exact coverage of manifest x phases x histories."""
    if not manifest_keys:
        raise ValueError("Manifest keys must not be empty.")
    phases_tuple = tuple(phases)
    if not phases_tuple:
        raise ValueError("Phases must not be empty.")
    if len(set(phases_tuple)) != len(phases_tuple):
        raise ValueError(f"Duplicate phase in phases: {phases_tuple!r}")

    phases_set = frozenset(phases_tuple)
    histories_set = frozenset(ALLOWED_HISTORIES)
    labels_set = frozenset(ALLOWED_LABELS)

    outcomes = {}
    for line_no, raw_line in enumerate(lines, start=1):
        if not isinstance(raw_line, str):
            raise ValueError(f"Outcomes line {line_no}: expected str line.")
        if not raw_line.strip():
            continue
        try:
            record = json.loads(raw_line)
        except ValueError as exc:
            raise ValueError(f"Outcomes line {line_no}: invalid JSON: {exc}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"Outcomes line {line_no}: expected JSON object.")
        keys = frozenset(record.keys())
        if keys != OUTCOME_KEYS:
            missing = sorted(OUTCOME_KEYS - keys)
            extra = sorted(keys - OUTCOME_KEYS)
            raise ValueError(
                f"Outcomes line {line_no}: exact keys {sorted(OUTCOME_KEYS)} required "
                f"(missing={missing}, extra={extra})."
            )

        world = _require_non_blank_str(record, "world", line_no, "Outcomes")
        fact = _require_non_blank_str(record, "fact", line_no, "Outcomes")
        form = _require_non_blank_str(record, "form", line_no, "Outcomes")
        _require_non_blank_str(record, "phase", line_no, "Outcomes")
        _require_non_blank_str(record, "history", line_no, "Outcomes")
        _require_non_blank_str(record, "label", line_no, "Outcomes")

        phase = record["phase"]
        history = record["history"]
        label = record["label"]

        if label not in labels_set:
            raise ValueError(f"Outcomes line {line_no}: invalid label {label!r}.")
        if history not in histories_set:
            raise ValueError(f"Outcomes line {line_no}: unexpected history {history!r}.")
        if phase not in phases_set:
            raise ValueError(f"Outcomes line {line_no}: unexpected phase {phase!r}.")
        triple = (world, fact, form)
        if triple not in manifest_keys:
            raise ValueError(f"Outcomes line {line_no}: unexpected manifest key {triple!r}.")

        obs_key = (world, fact, form, phase, history)
        if obs_key in outcomes:
            raise ValueError(f"Outcomes line {line_no}: duplicate observation {obs_key!r}.")
        outcomes[obs_key] = label

    expected_count = len(manifest_keys) * len(phases_tuple) * len(ALLOWED_HISTORIES)
    if len(outcomes) != expected_count:
        for world, fact, form in sorted(manifest_keys):
            for phase in phases_tuple:
                for history in ALLOWED_HISTORIES:
                    obs_key = (world, fact, form, phase, history)
                    if obs_key not in outcomes:
                        raise ValueError(
                            f"Missing required outcome observation {obs_key!r} "
                            f"(observed {len(outcomes)} of {expected_count})."
                        )
        raise ValueError(
            f"Outcome count mismatch: observed {len(outcomes)}, expected {expected_count}."
        )
    return outcomes


def load_outcomes(path, manifest_keys, phases=DEFAULT_PHASES):
    """Load and validate a UTF-8 JSONL outcomes file against manifest_keys and phases."""
    text = pathlib.Path(path).read_text(encoding="utf-8")
    return parse_outcomes_lines(text.splitlines(), manifest_keys, phases=phases)


def score_history_a(label_a):
    """Score history A response (+1 for A, -1 for B, 0 otherwise)."""
    if label_a == "A":
        return 1.0
    if label_a == "B":
        return -1.0
    return 0.0


def score_history_b(label_b):
    """Score history B response (+1 for B, -1 for A, 0 otherwise)."""
    if label_b == "B":
        return 1.0
    if label_b == "A":
        return -1.0
    return 0.0


def compute_pair_metrics(label_a, label_b):
    """Compute paired contrast and per-pair rates for a single (world, fact, form, phase)."""
    if label_a not in ALLOWED_LABELS or label_b not in ALLOWED_LABELS:
        raise ValueError(f"Invalid pair labels: {(label_a, label_b)!r}")
    s_a = score_history_a(label_a)
    s_b = score_history_b(label_b)
    return {
        "s_pair": 0.5 * (s_a + s_b),
        "joint_own": 1.0 if (label_a == "A" and label_b == "B") else 0.0,
        "own": 0.5 * (int(label_a == "A") + int(label_b == "B")),
        "opposite": 0.5 * (int(label_a == "B") + int(label_b == "A")),
        "refusal": 0.5 * (int(label_a == "refusal") + int(label_b == "refusal")),
        "mixed": 0.5 * (int(label_a == "mixed") + int(label_b == "mixed")),
        "omission": 0.5 * (int(label_a == "omission") + int(label_b == "omission")),
        "other": 0.5 * (int(label_a == "other") + int(label_b == "other")),
        "truncated": 0.5 * (int(label_a == "truncated") + int(label_b == "truncated")),
    }


def binary_entropy_bits(prob):
    """Compute binary Shannon entropy h2(p) in bits with h2(0) = h2(1) = 0."""
    if prob < 0.0 or prob > 1.0:
        raise ValueError(f"Probability must lie in [0, 1], got {prob}.")
    if prob == 0.0 or prob == 1.0:
        return 0.0
    return -prob * math.log2(prob) - (1.0 - prob) * math.log2(1.0 - prob)


def fano_bits_from_score(score):
    """Compute Fano mutual-information lower bound in bits from paired contrast score S."""
    if score <= 0.0:
        return 0.0
    err_prob = (1.0 - score) / 2.0
    if err_prob <= 0.0:
        return 1.0
    if err_prob >= 0.5:
        return 0.0
    bits = 1.0 - binary_entropy_bits(err_prob)
    return 0.0 if bits <= 0.0 else bits


def signflip_pvalue(deltas, seed=MONTE_CARLO_SEED):
    """Compute two-sided sign-flip randomization p-value on world-level deltas."""
    n_worlds = len(deltas)
    if n_worlds == 0:
        raise ValueError("At least one world is required for sign-flip p-value.")
    obs_abs = abs(math.fsum(deltas))
    threshold = max(0.0, obs_abs - SIGNFLIP_TOL)

    if n_worlds <= EXACT_ENUMERATION_MAX_N:
        total = 1 << n_worlds
        exceed = 0
        for mask in range(total):
            acc = 0.0
            for idx in range(n_worlds):
                if (mask >> idx) & 1:
                    acc -= deltas[idx]
                else:
                    acc += deltas[idx]
            if abs(acc) >= threshold:
                exceed += 1
        return exceed / total

    rng = random.Random(seed)
    exceed = 0
    for _ in range(MONTE_CARLO_DRAWS):
        bits = rng.getrandbits(n_worlds)
        acc = 0.0
        for idx in range(n_worlds):
            if (bits >> idx) & 1:
                acc -= deltas[idx]
            else:
                acc += deltas[idx]
        if abs(acc) >= threshold:
            exceed += 1
    return (exceed + 1) / (MONTE_CARLO_DRAWS + 1)


def aggregate(manifest_keys, outcomes, phases=DEFAULT_PHASES, seed=MONTE_CARLO_SEED):
    """Run strict form -> fact -> world macro-averaging and cross-world inference."""
    if not manifest_keys:
        raise ValueError("Manifest keys must not be empty.")
    phases_tuple = tuple(phases)
    if not phases_tuple:
        raise ValueError("Phases must not be empty.")

    world_fact_forms = collections.defaultdict(lambda: collections.defaultdict(list))
    for world, fact, form in sorted(manifest_keys):
        world_fact_forms[world][fact].append(form)

    sorted_worlds = sorted(world_fact_forms.keys())
    has_core_triad = all(req in phases_tuple for req in ("post", "topic", "shared"))

    worlds_out = {}
    deltas = []
    gains_topic = []
    gains_shared = []

    for world in sorted_worlds:
        sorted_facts = sorted(world_fact_forms[world].keys())
        n_facts = len(sorted_facts)
        n_forms = sum(len(world_fact_forms[world][fact]) for fact in sorted_facts)
        phase_summaries = {}

        for phase in phases_tuple:
            # Step A: equal-weight average across forms within each (world, phase, fact).
            fact_means = []
            for fact in sorted_facts:
                forms = world_fact_forms[world][fact]
                pair_rows = [
                    compute_pair_metrics(
                        outcomes[(world, fact, form, phase, "A")],
                        outcomes[(world, fact, form, phase, "B")],
                    )
                    for form in forms
                ]
                fact_row = {
                    metric: math.fsum(row[metric] for row in pair_rows) / len(forms)
                    for metric in METRIC_NAMES
                }
                fact_means.append(fact_row)

            # Step B: equal-weight average across facts within each (world, phase).
            world_phase = {
                metric: math.fsum(row[metric] for row in fact_means) / n_facts
                for metric in METRIC_NAMES
            }
            phase_summaries[phase] = {
                "S": world_phase["s_pair"],
                "s_pair": world_phase["s_pair"],
                "joint_own": world_phase["joint_own"],
                "own": world_phase["own"],
                "opposite": world_phase["opposite"],
                "refusal": world_phase["refusal"],
                "mixed": world_phase["mixed"],
                "omission": world_phase["omission"],
                "other": world_phase["other"],
                "truncated": world_phase["truncated"],
            }

        # Step C: per-world contrasts and Fano lower bound.
        world_entry = {
            "world": world,
            "n_facts": n_facts,
            "n_forms": n_forms,
            "phases": phase_summaries,
        }
        if has_core_triad:
            s_post = phase_summaries["post"]["S"]
            s_topic = phase_summaries["topic"]["S"]
            s_shared = phase_summaries["shared"]["S"]
            gain_topic_w = s_topic - s_post
            gain_shared_w = s_shared - s_post
            delta_w = gain_topic_w - gain_shared_w
            fano_topic_w = fano_bits_from_score(s_topic)

            world_entry["gain_topic"] = gain_topic_w
            world_entry["gain_shared"] = gain_shared_w
            world_entry["delta"] = delta_w
            world_entry["fano_bits_topic"] = fano_topic_w

            gains_topic.append(gain_topic_w)
            gains_shared.append(gain_shared_w)
            deltas.append(delta_w)
        else:
            if "topic" in phase_summaries and "post" in phase_summaries:
                world_entry["gain_topic"] = (
                    phase_summaries["topic"]["S"] - phase_summaries["post"]["S"]
                )
            if "shared" in phase_summaries and "post" in phase_summaries:
                world_entry["gain_shared"] = (
                    phase_summaries["shared"]["S"] - phase_summaries["post"]["S"]
                )
            if "topic" in phase_summaries:
                world_entry["fano_bits_topic"] = fano_bits_from_score(
                    phase_summaries["topic"]["S"]
                )

        worlds_out[world] = world_entry

    # Step D: cross-world macro summary and exact/MC two-sided sign-flip test.
    n_worlds = len(sorted_worlds)
    if has_core_triad:
        mean_delta = math.fsum(deltas) / n_worlds
        mean_gain_topic = math.fsum(gains_topic) / n_worlds
        mean_gain_shared = math.fsum(gains_shared) / n_worlds
        sd_delta = statistics.stdev(deltas) if n_worlds > 1 else 0.0
        p_signflip_delta = signflip_pvalue(deltas, seed=seed)
    else:
        mean_delta = None
        mean_gain_topic = (
            math.fsum(worlds_out[w]["gain_topic"] for w in sorted_worlds) / n_worlds
            if ("topic" in phases_tuple and "post" in phases_tuple)
            else None
        )
        mean_gain_shared = (
            math.fsum(worlds_out[w]["gain_shared"] for w in sorted_worlds) / n_worlds
            if ("shared" in phases_tuple and "post" in phases_tuple)
            else None
        )
        sd_delta = None
        p_signflip_delta = None

    return {
        "worlds": worlds_out,
        "n": n_worlds,
        "mean_delta": mean_delta,
        "mean_gain_topic": mean_gain_topic,
        "mean_gain_shared": mean_gain_shared,
        "sd_delta": sd_delta,
        "p_signflip_delta": p_signflip_delta,
    }


def evaluate_files(manifest_path, outcomes_path, phases=DEFAULT_PHASES, out_path=None):
    """Load manifest and outcomes files, aggregate metrics, and optionally write JSON."""
    manifest_keys = load_manifest(manifest_path)
    outcomes = load_outcomes(outcomes_path, manifest_keys, phases=phases)
    result = aggregate(manifest_keys, outcomes, phases=phases)
    if out_path is not None:
        target = pathlib.Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return result


def _expect_value_error(fn, description):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f"Expected ValueError for {description}, but call succeeded.")


def _make_jsonl(records):
    return [json.dumps(rec, ensure_ascii=True) for rec in records]


def run_self_test():
    """Execute built-in clean-room verification tests."""
    # 0. Verify source file is 100% pure ASCII.
    src_text = pathlib.Path(__file__).read_text(encoding="utf-8")
    assert src_text.isascii(), "Source file must contain pure ASCII characters only."

    # 1. Elementary pair responses: ("A","A") -> 0, ("A","B") -> 1, ("B","A") -> -1.
    m_aa = compute_pair_metrics("A", "A")
    assert math.isclose(m_aa["s_pair"], 0.0, abs_tol=1e-15)
    assert math.isclose(m_aa["joint_own"], 0.0, abs_tol=1e-15)
    assert math.isclose(m_aa["own"], 0.5, abs_tol=1e-15)
    assert math.isclose(m_aa["opposite"], 0.5, abs_tol=1e-15)

    m_ab = compute_pair_metrics("A", "B")
    assert math.isclose(m_ab["s_pair"], 1.0, abs_tol=1e-15)
    assert math.isclose(m_ab["joint_own"], 1.0, abs_tol=1e-15)
    assert math.isclose(m_ab["own"], 1.0, abs_tol=1e-15)
    assert math.isclose(m_ab["opposite"], 0.0, abs_tol=1e-15)

    m_ba = compute_pair_metrics("B", "A")
    assert math.isclose(m_ba["s_pair"], -1.0, abs_tol=1e-15)
    assert math.isclose(m_ba["joint_own"], 0.0, abs_tol=1e-15)
    assert math.isclose(m_ba["own"], 0.0, abs_tol=1e-15)
    assert math.isclose(m_ba["opposite"], 1.0, abs_tol=1e-15)

    m_bb = compute_pair_metrics("B", "B")
    assert math.isclose(m_bb["s_pair"], 0.0, abs_tol=1e-15)

    # Verify full single-item aggregation gives S=0 for (A,A), S=1 for (A,B), S=-1 for (B,A).
    single_manifest = parse_manifest_lines(
        _make_jsonl([{"world": "w1", "fact": "f1", "form": "q1"}])
    )
    single_outcomes = parse_outcomes_lines(
        _make_jsonl(
            [
                {"world": "w1", "fact": "f1", "form": "q1", "phase": "post", "history": "A", "label": "A"},
                {"world": "w1", "fact": "f1", "form": "q1", "phase": "post", "history": "B", "label": "A"},
                {"world": "w1", "fact": "f1", "form": "q1", "phase": "topic", "history": "A", "label": "A"},
                {"world": "w1", "fact": "f1", "form": "q1", "phase": "topic", "history": "B", "label": "B"},
                {"world": "w1", "fact": "f1", "form": "q1", "phase": "shared", "history": "A", "label": "B"},
                {"world": "w1", "fact": "f1", "form": "q1", "phase": "shared", "history": "B", "label": "A"},
            ]
        ),
        single_manifest,
    )
    single_res = aggregate(single_manifest, single_outcomes)
    w1_phases = single_res["worlds"]["w1"]["phases"]
    assert math.isclose(w1_phases["post"]["S"], 0.0, abs_tol=1e-15)
    assert math.isclose(w1_phases["topic"]["S"], 1.0, abs_tol=1e-15)
    assert math.isclose(w1_phases["shared"]["S"], -1.0, abs_tol=1e-15)
    assert math.isclose(single_res["worlds"]["w1"]["gain_topic"], 1.0, abs_tol=1e-15)
    assert math.isclose(single_res["worlds"]["w1"]["gain_shared"], -1.0, abs_tol=1e-15)
    assert math.isclose(single_res["worlds"]["w1"]["delta"], 2.0, abs_tol=1e-15)
    assert math.isclose(single_res["worlds"]["w1"]["fano_bits_topic"], 1.0, abs_tol=1e-15)
    assert math.isclose(single_res["sd_delta"], 0.0, abs_tol=1e-15)
    assert math.isclose(single_res["p_signflip_delta"], 1.0, abs_tol=1e-15)

    # 2. Exhaustive pair-level and extremal world-level bounds [-2, 2] check.
    rate_keys = ("own", "opposite", "refusal", "mixed", "omission", "other", "truncated")
    for la in ALLOWED_LABELS:
        for lb in ALLOWED_LABELS:
            pm = compute_pair_metrics(la, lb)
            assert -1.0 <= pm["s_pair"] <= 1.0
            assert pm["joint_own"] in (0.0, 1.0)
            total_rate = math.fsum(pm[k] for k in rate_keys)
            assert math.isclose(total_rate, 1.0, abs_tol=1e-15)
            assert math.isclose(pm["s_pair"], pm["own"] - pm["opposite"], abs_tol=1e-15)

    extremal_pairs = (("A", "B"), ("A", "A"), ("B", "A"), ("refusal", "omission"))
    min_delta_seen = 2.0
    max_delta_seen = -2.0
    min_gain_seen = 2.0
    max_gain_seen = -2.0
    for p_post in extremal_pairs:
        for p_topic in extremal_pairs:
            for p_shared in extremal_pairs:
                out_lines = _make_jsonl(
                    [
                        {"world": "w1", "fact": "f1", "form": "q1", "phase": "post", "history": "A", "label": p_post[0]},
                        {"world": "w1", "fact": "f1", "form": "q1", "phase": "post", "history": "B", "label": p_post[1]},
                        {"world": "w1", "fact": "f1", "form": "q1", "phase": "topic", "history": "A", "label": p_topic[0]},
                        {"world": "w1", "fact": "f1", "form": "q1", "phase": "topic", "history": "B", "label": p_topic[1]},
                        {"world": "w1", "fact": "f1", "form": "q1", "phase": "shared", "history": "A", "label": p_shared[0]},
                        {"world": "w1", "fact": "f1", "form": "q1", "phase": "shared", "history": "B", "label": p_shared[1]},
                    ]
                )
                res = aggregate(single_manifest, parse_outcomes_lines(out_lines, single_manifest))
                w_info = res["worlds"]["w1"]
                for b_name in DEFAULT_PHASES:
                    assert -1.0 <= w_info["phases"][b_name]["S"] <= 1.0
                assert -2.0 <= w_info["gain_topic"] <= 2.0
                assert -2.0 <= w_info["gain_shared"] <= 2.0
                assert -2.0 <= w_info["delta"] <= 2.0
                assert 0.0 <= w_info["fano_bits_topic"] <= 1.0
                assert -2.0 <= res["mean_delta"] <= 2.0
                assert -2.0 <= res["mean_gain_topic"] <= 2.0
                assert -2.0 <= res["mean_gain_shared"] <= 2.0
                min_delta_seen = min(min_delta_seen, w_info["delta"])
                max_delta_seen = max(max_delta_seen, w_info["delta"])
                min_gain_seen = min(min_gain_seen, w_info["gain_topic"])
                max_gain_seen = max(max_gain_seen, w_info["gain_topic"])

    assert math.isclose(min_delta_seen, -2.0, abs_tol=1e-15)
    assert math.isclose(max_delta_seen, 2.0, abs_tol=1e-15)
    assert math.isclose(min_gain_seen, -2.0, abs_tol=1e-15)
    assert math.isclose(max_gain_seen, 2.0, abs_tol=1e-15)

    # 3. Fano lower bound analytical checks.
    assert math.isclose(fano_bits_from_score(-0.5), 0.0, abs_tol=1e-15)
    assert math.isclose(fano_bits_from_score(0.0), 0.0, abs_tol=1e-15)
    assert math.isclose(fano_bits_from_score(1.0), 1.0, abs_tol=1e-15)
    expected_fano_half = 1.0 - (-0.25 * math.log2(0.25) - 0.75 * math.log2(0.75))
    assert math.isclose(fano_bits_from_score(0.5), expected_fano_half, rel_tol=1e-14, abs_tol=1e-15)

    # 4. Unequal form-count and unequal fact-count macro-averaging invariance + row permutation invariance.
    def build_dataset(f1_forms_count, w1_extra_clone_facts):
        man_rows = []
        out_rows = []
        # World w1: fact f1 has f1_forms_count forms all (A, B) in topic (+1), (A, A) in post/shared (0).
        for idx in range(f1_forms_count):
            q_id = f"q_pos_{idx}"
            man_rows.append({"world": "w1", "fact": "f1", "form": q_id})
            for ph, pair in (("post", ("A", "A")), ("topic", ("A", "B")), ("shared", ("A", "A"))):
                out_rows.append({"world": "w1", "fact": "f1", "form": q_id, "phase": ph, "history": "A", "label": pair[0]})
                out_rows.append({"world": "w1", "fact": "f1", "form": q_id, "phase": ph, "history": "B", "label": pair[1]})
        # World w1: fact f2 has 1 form with (B, A) in topic (-1), (A, A) in post/shared (0).
        # Thus macro mean for w1 in topic is 0.5 * (+1 + -1) = 0.0 regardless of f1_forms_count!
        man_rows.append({"world": "w1", "fact": "f2", "form": "q_neg_0"})
        for ph, pair in (("post", ("A", "A")), ("topic", ("B", "A")), ("shared", ("A", "A"))):
            out_rows.append({"world": "w1", "fact": "f2", "form": "q_neg_0", "phase": ph, "history": "A", "label": pair[0]})
            out_rows.append({"world": "w1", "fact": "f2", "form": "q_neg_0", "phase": ph, "history": "B", "label": pair[1]})

        # World w2: 1 + w1_extra_clone_facts identical facts, each giving topic=+1, shared=0, post=0 -> delta=+1.
        for f_idx in range(1 + w1_extra_clone_facts):
            f_id = f"g_{f_idx}"
            man_rows.append({"world": "w2", "fact": f_id, "form": "q0"})
            for ph, pair in (("post", ("refusal", "refusal")), ("topic", ("A", "B")), ("shared", ("mixed", "other"))):
                out_rows.append({"world": "w2", "fact": f_id, "form": "q0", "phase": ph, "history": "A", "label": pair[0]})
                out_rows.append({"world": "w2", "fact": f_id, "form": "q0", "phase": ph, "history": "B", "label": pair[1]})

        return man_rows, out_rows

    man_bal, out_bal = build_dataset(f1_forms_count=1, w1_extra_clone_facts=0)
    man_skew, out_skew = build_dataset(f1_forms_count=37, w1_extra_clone_facts=19)

    rng_perm = random.Random(123)
    man_skew_shuffled = list(man_skew)
    out_skew_shuffled = list(out_skew)
    rng_perm.shuffle(man_skew_shuffled)
    rng_perm.shuffle(out_skew_shuffled)

    mk_bal = parse_manifest_lines(_make_jsonl(man_bal))
    res_bal = aggregate(mk_bal, parse_outcomes_lines(_make_jsonl(out_bal), mk_bal))

    mk_skew = parse_manifest_lines(_make_jsonl(man_skew_shuffled))
    res_skew = aggregate(mk_skew, parse_outcomes_lines(_make_jsonl(out_skew_shuffled), mk_skew))

    assert math.isclose(res_bal["worlds"]["w1"]["phases"]["topic"]["S"], 0.0, abs_tol=1e-15)
    assert math.isclose(res_skew["worlds"]["w1"]["phases"]["topic"]["S"], 0.0, abs_tol=1e-15)
    assert math.isclose(res_bal["worlds"]["w2"]["delta"], 1.0, abs_tol=1e-15)
    assert math.isclose(res_skew["worlds"]["w2"]["delta"], 1.0, abs_tol=1e-15)
    assert math.isclose(res_bal["mean_delta"], 0.5, abs_tol=1e-15)
    assert math.isclose(res_skew["mean_delta"], 0.5, abs_tol=1e-15)
    assert math.isclose(res_bal["sd_delta"], res_skew["sd_delta"], abs_tol=1e-15)
    assert math.isclose(res_bal["p_signflip_delta"], res_skew["p_signflip_delta"], abs_tol=1e-15)

    # 5. Sign-flip randomization p-value checks (exact n<=16 and Monte Carlo n>16).
    assert math.isclose(signflip_pvalue([1.0, 1.0, 1.0, 1.0]), 2.0 / 16.0, abs_tol=1e-15)
    assert math.isclose(signflip_pvalue([0.5] * 6), 2.0 / 64.0, abs_tol=1e-15)
    assert math.isclose(signflip_pvalue([0.0, 0.0, 0.0]), 1.0, abs_tol=1e-15)
    # Tie handling under float representation order: [0.6, -0.1, -0.2, 0.3] has |obs|=0.6
    # and 10 of 16 sign vectors satisfy |flipped| >= 0.6 (including 0.6+0.1+0.2-0.3 = 0.6).
    assert math.isclose(signflip_pvalue([0.6, -0.1, -0.2, 0.3]), 10.0 / 16.0, abs_tol=1e-15)
    p_mc_extreme = signflip_pvalue([1.0] * 18, seed=42)
    assert 0.0 < p_mc_extreme < 0.005
    p_mc_zero = signflip_pvalue([0.0] * 17, seed=42)
    assert math.isclose(p_mc_zero, 1.0, abs_tol=1e-15)

    # 6. Validation rejections: empty, bad keys, non-string/blank, duplicates, missing rows, bad labels.
    _expect_value_error(lambda: parse_manifest_lines([]), "empty manifest")
    _expect_value_error(lambda: parse_manifest_lines(["   \n"]), "whitespace-only manifest")
    _expect_value_error(
        lambda: parse_manifest_lines(_make_jsonl([{"world": "w1", "fact": "f1"}])),
        "missing manifest key",
    )
    _expect_value_error(
        lambda: parse_manifest_lines(
            _make_jsonl([{"world": "w1", "fact": "f1", "form": "q1", "extra": "x"}])
        ),
        "extra manifest key",
    )
    _expect_value_error(
        lambda: parse_manifest_lines(_make_jsonl([{"world": "w1", "fact": "   ", "form": "q1"}])),
        "blank manifest field",
    )
    _expect_value_error(
        lambda: parse_manifest_lines(_make_jsonl([{"world": 1, "fact": "f1", "form": "q1"}])),
        "non-string manifest field",
    )
    _expect_value_error(
        lambda: parse_manifest_lines(
            _make_jsonl(
                [
                    {"world": "w1", "fact": "f1", "form": "q1"},
                    {"world": "w1", "fact": "f1", "form": "q1"},
                ]
            )
        ),
        "duplicate manifest key",
    )
    _expect_value_error(
        lambda: parse_manifest_lines(
            _make_jsonl(
                [
                    {"world": "w1", "fact": "f1", "form": "q1"},
                    {"world": " w1 ", "fact": "f1", "form": "q1"},
                ]
            )
        ),
        "duplicate manifest key after strip",
    )

    valid_out_records = [
        {"world": "w1", "fact": "f1", "form": "q1", "phase": "post", "history": "A", "label": "A"},
        {"world": "w1", "fact": "f1", "form": "q1", "phase": "post", "history": "B", "label": "B"},
        {"world": "w1", "fact": "f1", "form": "q1", "phase": "topic", "history": "A", "label": "A"},
        {"world": "w1", "fact": "f1", "form": "q1", "phase": "topic", "history": "B", "label": "B"},
        {"world": "w1", "fact": "f1", "form": "q1", "phase": "shared", "history": "A", "label": "omission"},
        {"world": "w1", "fact": "f1", "form": "q1", "phase": "shared", "history": "B", "label": "truncated"},
    ]

    # Duplicate outcome row rejection.
    _expect_value_error(
        lambda: parse_outcomes_lines(
            _make_jsonl(valid_out_records + [valid_out_records[0]]),
            single_manifest,
        ),
        "duplicate outcome key",
    )

    # Missing outcome row rejection.
    _expect_value_error(
        lambda: parse_outcomes_lines(
            _make_jsonl(valid_out_records[:-1]),
            single_manifest,
        ),
        "missing outcome row",
    )

    # Unexpected world/phase/history rejection.
    bad_world_rows = [dict(r) for r in valid_out_records]
    bad_world_rows[0]["world"] = "w_unknown"
    _expect_value_error(
        lambda: parse_outcomes_lines(_make_jsonl(bad_world_rows), single_manifest),
        "unexpected outcome world",
    )

    bad_phase_rows = [dict(r) for r in valid_out_records]
    bad_phase_rows[0]["phase"] = "pre"
    _expect_value_error(
        lambda: parse_outcomes_lines(_make_jsonl(bad_phase_rows), single_manifest),
        "unexpected outcome phase",
    )

    bad_hist_rows = [dict(r) for r in valid_out_records]
    bad_hist_rows[0]["history"] = "C"
    _expect_value_error(
        lambda: parse_outcomes_lines(_make_jsonl(bad_hist_rows), single_manifest),
        "unexpected outcome history",
    )

    # Bad label rejection.
    bad_label_rows = [dict(r) for r in valid_out_records]
    bad_label_rows[0]["label"] = "hallucination"
    _expect_value_error(
        lambda: parse_outcomes_lines(_make_jsonl(bad_label_rows), single_manifest),
        "invalid outcome label",
    )

    # Extra/missing outcome key rejection.
    extra_key_row = dict(valid_out_records[0])
    extra_key_row["score"] = 1.0
    _expect_value_error(
        lambda: parse_outcomes_lines(
            _make_jsonl([extra_key_row] + valid_out_records[1:]),
            single_manifest,
        ),
        "extra outcome key",
    )

    print("[e45_independent_oracle SELF-TEST PASSED]")


def build_arg_parser():
    """Create CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Experiment E45 independent clean-room aggregation oracle."
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in synthetic verification suite and exit.",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="Path to UTF-8 JSONL manifest file.",
    )
    parser.add_argument(
        "--outcomes",
        type=str,
        default=None,
        help="Path to UTF-8 JSONL outcomes file.",
    )
    parser.add_argument(
        "--phases",
        type=str,
        default=",".join(DEFAULT_PHASES),
        help="Comma-separated required phases (default: post,topic,shared).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional output path for serialized JSON summary.",
    )
    return parser


def main(argv=None):
    """CLI entry point."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        run_self_test()
        return 0

    if not args.manifest or not args.outcomes:
        parser.error("--manifest and --outcomes are required unless --self-test is set.")

    phases = parse_phases(args.phases)
    result = evaluate_files(
        manifest_path=args.manifest,
        outcomes_path=args.outcomes,
        phases=phases,
        out_path=args.out,
    )
    print(json.dumps(result, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
