"""Shared deterministic wrapper and exact TOST / scale-invariant statistical helpers for Series P26 (E34-E37)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for _dep in (HERE, REPO / "study-25", REPO / "study-24"):
    if _dep.is_dir() and str(_dep) not in sys.path:
        sys.path.insert(0, str(_dep))

import engine25 as e25
from engine25 import (  # noqa: F401
    BUDGETS,
    EDIT_STEPS,
    KV_GAINS,
    MASKS_3OF7,
    MASKS_SCHUR,
    MODEL_SPECS,
    REAL_FACTS,
    RELATIONS,
    REPUBLICS_32,
    RTOL_DEFAULT,
    UnifiedCausalLMWrapper,
    build_split_examples,
    canonical_hash,
    compute_exact_prenorm_kv_deltas,
    compute_kv_layer_factors_from_qr,
    compute_subspace_predictor_pair,
    configure_determinism,
    encode_word_ids,
    format_prompt_permuted,
    precompute_alphaedit_right_qr,
    precompute_memit_right_qr,
    relative_cost_sign,
    relative_higher_better_sign,
    report_metric,
    save_json,
    score_blind_predictors_7x7,
    sha256_file,
    solve_box_slack_qp_exact,
    solve_ridge_cost,
    verify_exclusive_gpus,
    verify_protocol_lock,
)

GAINS_14 = (0.10, 0.15, 0.20, 0.30, 0.40, 0.55, 0.70, 0.85, 1.00, 1.15, 1.30, 1.75, 3.00, 5.00)


def format_prompt_named(
    split: str,
    tmpl_idx: int,
    entity_name: str,
    rel_idx: int,
    rel_perm: list[int] | None = None,
) -> str:
    """Format canonical split-disjoint republic prompt for an explicit surface `entity_name`."""
    name = str(entity_name)
    noun, short, _ = RELATIONS[rel_idx if rel_perm is None else rel_perm[rel_idx]]
    if split == "train":
        templates = (
            f"Official Gazette: The {noun} of {name} is",
            f"State Almanac: In {name}, the {noun} is",
            f"Charter Record: {name} maintains a {short} classified as",
            f"Ministry Ledger: For {name}, the active {short} remains",
        )
    elif split == "dev":
        templates = (
            f"Reference Manual: Under {name} law, the {noun} is",
            f"Fact Sheet for {name}: Its {short} is recorded as",
            f"Constitutional Index: The {noun} established in {name} is",
            f"Archive Entry: {name} operates under a {short} designated as",
            f"Registry Bulletin: In the state of {name}, the {noun} is",
            f"Legal Compendium: {name} defines its official {short} as",
            f"Civic Digest: The recognized {noun} for {name} is",
            f"Chancery Note: {name} keeps a {short} listed as",
        )
    elif split == "test":
        templates = (
            f"Treaty Digest: For {name}, the established {noun} is",
            f"Diplomatic Handbook: The republic of {name} uses a {short} that is",
            f"Foreign Office Brief: In {name}, the constitutional {noun} is",
            f"Consular Guide: {name} follows a {short} formally described as",
            f"Parliamentary Survey: The {noun} governing {name} is",
            f"World States Yearbook: {name} is organized around a {short} that is",
            f"Sovereign Atlas: Throughout {name}, the {noun} remains",
            f"International Register: {name} applies a {short} known as",
            f"Envoy Memorandum: Regarding {name}, its {noun} is",
            f"Commonwealth Directory: {name} upholds a {short} characterized as",
            f"Judicial Almanac: Within {name}, the standing {noun} is",
            f"Institutional Yearbook: {name} has a {short} recorded as",
        )
    else:
        raise ValueError(f"Unknown split {split!r}")
    return templates[tmpl_idx]


def build_named_world_examples(
    entity_rows: list[tuple[str, np.ndarray]],
    split: str,
    rel_perm: list[int] | None = None,
) -> tuple[list[str], list[str], list[int]]:
    """Build `(prompts, target_words, entity_row_indices)` for an arbitrary list of `(surface_name, 7-bit row)` pairs.
    Supports co-trained aliases where entity 0 contributes two `(name, same_row)` entries."""
    n_forms = 4 if split == "train" else (8 if split == "dev" else 12)
    prompts: list[str] = []
    words: list[str] = []
    row_ids: list[int] = []
    for row_i, (surf_name, bits7) in enumerate(entity_rows):
        for r in range(7):
            r_lex = r if rel_perm is None else rel_perm[r]
            _, _, pair_w = RELATIONS[r_lex]
            w = pair_w[int(bits7[r])]
            for tmpl_i in range(n_forms):
                prompts.append(format_prompt_named(split, tmpl_i, surf_name, r, rel_perm=rel_perm))
                words.append(w)
                row_ids.append(row_i)
    return prompts, words, row_ids
