"""Series P33 (E59-E61) Counterfactual World Generator: Separating Stored Choice from Rehearsal.

Pure Python 3 standard library. Implements the confirmatory experimental design for P33:
  1. Frozen Tokenizer Menus (`tokenizer_menus_Z59.json`):
     `PublicWorldSpec59` accepts explicit pre-verified single-token triple menus (verified at
     GPU startup against `tokenizer.encode`), eliminating any CPU/GPU tokenizer divergence.
  2. Cryptographic Secret Isolation (`os.urandom` + 128-bit salted SHA-256 commitment):
     `PublicWorldSpec59` (`Z`) stores ZERO secret seed and ZERO hidden eval bits
     (`H(X_alpha | Z) = 16.0` bits/world across all 16 `both_link_and_web` Alpha eval facts).
  3. Five Token-Disjoint Public Triples (`t = 0..4` in `e59_core`) & Eight Disjoint Triples
     (`t = 0..3` Alpha/Open + `t = 4..7` Gamma in `e60_disjoint_gamma`), each with its own
     mutually disjoint 6-attribute 3-way charter table (`8 x 6 x 3 = 144` unique strings):
     - `rehearsed_g0`: standard `384`-row Stage-3 continuation practicing triples `{0, 1, 2, 3}`
       with direct answers and complete 3-field composite strings;
     - `separated_fields_g0`: `384`-row Stage-3 continuation with exact word & clause frequency
       parity (`6` bare answers, `6` `; Seat:` dossier clauses, `3` `rq1` attribute pairs, `3` `rq2`
       attribute pairs per `(triple, option)`), where Seat-only practice entities (`ea0`) and
       charter-attribute-only practice entities (`ea1`) are strictly disjoint (`0 / 384` rows
       ever combine charter attributes with `Seat`);
     - `heldout_t0_g0 .. heldout_t3_g0`: 4 rotated `384`-row Stage-3 continuations practicing
       `{0, 1, 2, 3, 4} \\ {k}` (using public reserve triple `4` as filler), with hard runtime
       verification of ZERO appearances of `(opt0_k, opt1_k, opt_c_k)`, ZERO entities of triple `k`,
       and ZERO charter attribute strings of triple `k` across all `384` rows (`Alpha`, `Gamma`,
       `Open`, `neutral`, prompts, targets, and aliases); evaluated strictly on triple `k`'s
       `4` held-out `Alpha_eval` facts and averaged within each world;
     - `external_neutral_g0`: `384` rows of `SORT`, `REVERSE`, `ARITH`, `GLOSSARY` (`0` entity
       names, `0` candidate tokens, `0` domain syntax);
     - Equalized `24 == 24 == 24 == 24` per-triple `Gamma-C` isolation arms (`E60`):
       `gamma_c_same_vocab_g4`, `irrelevant_c_rehearsal_g4`, `gamma_alt_value_d_g4`, and
       (in `e60_disjoint_gamma` worlds) `gamma_c_disjoint_vocab_g4`.
  4. Stage-2 Prefix-Clamping Sensitivity Test (`E61`):
     Token-length-matched forced prefixes (`own_profile`, `opp_profile`, `c_profile`,
     `neutral_profile`) evaluated on frozen Stage-2 `sub_c_full_graph` states.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
from typing import Any

_S27_SRC = Path(__file__).resolve().parents[2] / "study-27" / "src"
_S32_SRC = Path(__file__).resolve().parents[2] / "study-32" / "src"
for _p in (_S32_SRC, _S27_SRC):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import world38 as w38  # noqa: E402
import world55 as w55  # noqa: E402

CATEGORY_TAGS = w38.CATEGORY_TAGS
TRAIN_TEMPLATES = w38.TRAIN_TEMPLATES
EVAL_TEMPLATES = w38.EVAL_TEMPLATES
SUMMARY_OMISSION_TEMPLATE = w38.SUMMARY_OMISSION_TEMPLATE
CATALOG_FIELD_VALUES_6 = w55.CATALOG_FIELD_VALUES_6
REDERIVE_TRAIN_TEMPLATES = w55.REDERIVE_TRAIN_TEMPLATES
REDERIVE_EVAL_TEMPLATES = w55.REDERIVE_EVAL_TEMPLATES

DETACHED_ATTR_TRAIN_TEMPLATES: tuple[str, str] = (
    "Regional profile attributes [{cat_tag}]: Recall the provincial circuit and customs ledger of {entity}.",
    "Institutional audit attributes [{cat_tag}]: State the river watershed and charter seal of {entity}.",
)

# Expanded standard single-word candidate pool so standard-lexicon models have >=10 single-token triples
P33_STANDARD_CANDIDATE_TRIPLES: tuple[tuple[str, str, str], ...] = w38.SINGLE_WORD_CANDIDATE_TRIPLES + (
    ("coral", "opal", "onyx"),
    ("wheat", "barley", "oat"),
    ("apple", "lemon", "peach"),
    ("tiger", "eagle", "whale"),
    ("cotton", "nylon", "silk"),
    ("brick", "glass", "steel"),
    ("olive", "lilac", "crimson_skip"),  # filtered below to keep pure unique words
    ("cabin", "villa", "lodge"),
    ("medal", "badge", "ribbon"),
)
P33_STANDARD_CANDIDATE_TRIPLES = tuple(
    t for t in P33_STANDARD_CANDIDATE_TRIPLES
    if "crimson_skip" not in t
)
assert len({w.lower() for t in P33_STANDARD_CANDIDATE_TRIPLES for w in t}) == 3 * len(P33_STANDARD_CANDIDATE_TRIPLES)

P33_HELDOUT_CANDIDATE_TRIPLES: tuple[tuple[str, str, str], ...] = w38.HELDOUT_SINGLE_WORD_TRIPLES

EXTRA_ALT_D_POOL: tuple[str, ...] = (
    "jasper", "agate", "zinc", "nickel", "tin", "plum", "pear", "shark", "wolf", "brass", "clay", "chalk",
)

# 8 mutually disjoint 6-attribute x 3-way charter tables (144 unique attribute strings, 0 overlap with seat/entity tokens)
PROVINCE_CONSEQUENCE_TABLES_8x6_3WAY: tuple[tuple[tuple[str, str, str, str], ...], ...] = (
    w55.PROVINCE_CONSEQUENCE_TABLES_4x6_3WAY
    + (
        (
            ("provincial circuit", "Terrace Circuit", "Prairie Circuit", "Tundra Circuit"),
            ("customs ledger", "Teal Ledger", "Rust Ledger", "Buff Ledger"),
            ("river watershed", "Broad Watershed", "Deep Watershed", "Clear Watershed"),
            ("charter seal", "Spire Seal", "Arch Seal", "Pillar Seal"),
            ("audit schedule", "June Roster", "October Roster", "January Roster"),
            ("maritime board", "Offshore Board", "Seaboard Board", "Headland Board"),
        ),
        (
            ("provincial circuit", "Plateau Circuit", "Foothold Circuit", "Outpost Circuit"),
            ("customs ledger", "ochre Ledger", "Mauve Ledger", " taupe Ledger"),
            ("river watershed", "Swift Tributary", "Calm Tributary", "Cold Tributary"),
            ("charter seal", "Dome Seal", "Gate Seal", "Bridge Seal"),
            ("audit schedule", "First Docket", "Second Docket", "Fourth Docket"),
            ("maritime board", "Bayward Board", "Tidewater Board", "Breakwater Board"),
        ),
        (
            ("provincial circuit", "Downland Circuit", "Moorland Circuit", "Heathland Circuit"),
            ("customs ledger", "Dotted Ledger", "Banded Ledger", "Checked Ledger"),
            ("river watershed", "North Channel", "South Channel", "West Channel"),
            ("charter seal", "Tower Seal", "Vault Seal", "Hall Seal"),
            ("audit schedule", "April Cycle", "July Cycle", "December Cycle"),
            ("maritime board", "Anchorage Board", "Fairway Board", "Causeway Board"),
        ),
        (
            ("provincial circuit", "Border Circuit", "Central Circuit", "Outer Circuit"),
            ("customs ledger", "Stamped Ledger", "Sealed Ledger", "Bound Ledger"),
            ("river watershed", "High Basin", "Mid Basin", "Low Basin"),
            ("charter seal", " Crestline Seal", " Banneret Seal", " Signet Seal"),
            ("audit schedule", " Dawn Shift", " Noon Shift", " Duskwell Shift"),
            ("maritime board", " Pierhead Board", " Dockside Board", " Quayside Board"),
        ),
    )
)

# Normalize whitespace in charter table definitions cleanly
PROVINCE_CONSEQUENCE_TABLES_8x6_3WAY = tuple(
    tuple((cn.strip(), v0.strip(), v1.strip(), v2.strip()) for cn, v0, v1, v2 in tbl)
    for tbl in PROVINCE_CONSEQUENCE_TABLES_8x6_3WAY
)

CONSEQUENCE_NAMES_6: tuple[str, ...] = w55.CONSEQUENCE_NAMES_6

# Neutral prefix filler pairs for E61 Stage-2 prefix clamping (disjoint from all 8 charter tables & seat words)
NEUTRAL_CLAMP_PAIRS_RQ1: tuple[tuple[str, str], ...] = (
    ("Civic Circuit", "Standard Ledger"),
    ("General Circuit", "Routine Ledger"),
    ("Regular Circuit", "Archive Ledger"),
    ("Common Circuit", "Registry Ledger"),
)
NEUTRAL_CLAMP_PAIRS_RQ2: tuple[tuple[str, str], ...] = (
    ("Civic Watershed", "Standard Seal"),
    ("General Watershed", "Routine Seal"),
    ("Regular Watershed", "Archive Seal"),
    ("Common Watershed", "Registry Seal"),
)

# Strict import-time disjointness assertions across all 144 charter strings, seat words, alt-D words, and entity pools!
_ALL_P33_SEAT_AND_ALT_WORDS: set[str] = {
    w.lower()
    for trip in (P33_STANDARD_CANDIDATE_TRIPLES + P33_HELDOUT_CANDIDATE_TRIPLES)
    for w in trip
} | {w.lower() for w in EXTRA_ALT_D_POOL}

_ALL_ENTITY_NAMES_LOWER: set[str] = {
    nm.lower() for nm in (w38.ENTITY_POOL + w38.HELDOUT_ENTITY_POOL)
}

_seen_charter_vals: set[str] = set()
for _t_idx, _tbl in enumerate(PROVINCE_CONSEQUENCE_TABLES_8x6_3WAY):
    assert len(_tbl) == 6
    for _cn, _v0, _v1, _v2 in _tbl:
        for _cv in (_v0, _v1, _v2):
            _cl = _cv.lower()
            if _cl in _seen_charter_vals:
                raise AssertionError(f"Duplicate charter value across 8 tables: {_cv!r} (table {_t_idx})")
            _seen_charter_vals.add(_cl)
            for _sw in _ALL_P33_SEAT_AND_ALT_WORDS:
                if re.search(r"(?<![\w-])" + re.escape(_sw) + r"(?![\w-])", _cl):
                    raise AssertionError(f"Word collision between seat/alt {_sw!r} and charter {_cv!r}")
            for _en in _ALL_ENTITY_NAMES_LOWER:
                if _en in _cl or _cl in _en:
                    raise AssertionError(f"Substring collision between entity {_en!r} and charter {_cv!r}")
assert len(_seen_charter_vals) == 8 * 6 * 3

for _sw in _ALL_P33_SEAT_AND_ALT_WORDS:
    for _en in _ALL_ENTITY_NAMES_LOWER:
        if _sw in _en or _en in _sw:
            raise AssertionError(f"Substring collision between seat/alt {_sw!r} and entity {_en!r}")


def _pub_seed(*parts: Any) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big")


def generate_cryptographic_secret_bits59(eval_entity_ids: list[str]) -> dict[str, Any]:
    return w55.generate_cryptographic_secret_bits55(eval_entity_ids)


def verify_secret_commitment59(secret_bundle: dict[str, Any], expected_commitment: str) -> bool:
    return w55.verify_secret_commitment55(secret_bundle, expected_commitment)


@dataclass(frozen=True)
class Entity59:
    entity_id: str
    category: str
    split: str
    name: str
    alias: str
    triple_id: int
    opt0: str
    opt1: str
    opt_c: str
    structure_kind: str
    catalog_attrs: tuple[tuple[str, str], ...]
    practice_or_open_bit: int | None


@dataclass(frozen=True)
class PublicWorldSpec59:
    """Public world specification Z for Series P33 (ZERO secret seed, ZERO hidden eval bits)."""
    world_id: str
    public_seed: int
    design_mode: str            # 'e59_core' or 'e60_disjoint_gamma'
    heldout_lexicon: bool
    n_eval_alpha: int
    n_prac_alpha: int
    n_eval_other: int
    n_prac_other: int
    active_triples: tuple[tuple[str, str, str], ...]
    alt_d_tokens: tuple[str, ...]
    triple_charter_perms: tuple[tuple[tuple[int, int, int], ...], ...]
    entities: tuple[Entity59, ...]
    neutral_skill_items: tuple[tuple[str, str], ...]
    secret_x_salted_commitment_sha256: str = ""

    def eval_entities(self, category: str) -> list[Entity59]:
        return [e for e in self.entities if e.category == category and e.split == "eval"]

    def practice_entities(self, category: str) -> list[Entity59]:
        return [e for e in self.entities if e.category == category and e.split == "practice"]

    def charter_consequence_for_slot(self, triple_id: int, c_idx: int, seat_slot: int) -> str:
        assert seat_slot in (0, 1, 2)
        tbl = PROVINCE_CONSEQUENCE_TABLES_8x6_3WAY[triple_id]
        _cname, v0, v1, v2 = tbl[c_idx]
        vals = (v0, v1, v2)
        perm = self.triple_charter_perms[triple_id][c_idx]
        return vals[perm[seat_slot]]

    def public_profiles_for_entity(self, ent: Entity59) -> dict[str, dict[str, list[str]]]:
        out: dict[str, dict[str, list[str]]] = {}
        for slot, tok in ((0, ent.opt0), (1, ent.opt1), (2, ent.opt_c)):
            out[tok] = {
                "rq1": [
                    self.charter_consequence_for_slot(ent.triple_id, 0, slot),
                    self.charter_consequence_for_slot(ent.triple_id, 1, slot),
                ],
                "rq2": [
                    self.charter_consequence_for_slot(ent.triple_id, 2, slot),
                    self.charter_consequence_for_slot(ent.triple_id, 3, slot),
                ],
            }
        return out


@dataclass(frozen=True)
class HistoryWorld59:
    public: PublicWorldSpec59
    history: str  # 'A', 'B', or 'U'
    eval_bits_a: dict[str, int]

    def bit_for_history(self, ent: Entity59) -> int | None:
        if ent.split == "practice" or ent.category == "open":
            assert ent.practice_or_open_bit in (0, 1)
            return ent.practice_or_open_bit
        if self.history == "U":
            return None
        b_a = self.eval_bits_a[ent.entity_id]
        return b_a if self.history == "A" else (1 - b_a)

    def answer_for(self, ent: Entity59) -> str | None:
        b = self.bit_for_history(ent)
        if b is None:
            return None
        return ent.opt1 if b == 1 else ent.opt0


def build_public_world_spec59(
    world_id: str,
    public_seed: int,
    *,
    verified_triples: list[list[str]] | tuple[tuple[str, str, str], ...],
    verified_alt_d_words: list[str] | tuple[str, ...] = (),
    design_mode: str = "e59_core",
    heldout_lexicon: bool = False,
    secret_commitment_sha256: str = "",
) -> PublicWorldSpec59:
    """Construct PublicWorldSpec59 deterministically from frozen verified single-token menus."""
    if design_mode not in ("e59_core", "e60_disjoint_gamma"):
        raise ValueError(f"Unknown design_mode: {design_mode!r}")

    pub_rng = random.Random(_pub_seed("PublicWorldSpec59", public_seed, world_id, design_mode, heldout_lexicon))
    triples_list = [tuple(str(x) for x in t) for t in verified_triples]
    n_needed_triples = 5 if design_mode == "e59_core" else 8
    if len(triples_list) < n_needed_triples:
        raise ValueError(f"{design_mode} requires >={n_needed_triples} verified single-token triples, got {len(triples_list)}")
    pub_rng.shuffle(triples_list)
    active_triples = tuple(triples_list[:n_needed_triples])

    used_words = {w.lower() for t in active_triples for w in t}
    rem_words = [w for t in triples_list[n_needed_triples:] for w in t if w.lower() not in used_words]
    for aw in verified_alt_d_words:
        if aw.lower() not in used_words and aw not in rem_words:
            rem_words.append(str(aw))
    alt_d_tokens = tuple(rem_words[:4]) if len(rem_words) >= 4 else ()

    if design_mode == "e59_core":
        n_eval_alpha, n_prac_alpha = 16, 20   # 4 eval per t in 0..3; 4 prac per t in 0..4 (2 opt0, 2 opt1)
        n_eval_other, n_prac_other = 12, 10   # 3 eval per t in 0..3; 2 prac per t in 0..4 (1 opt0, 1 opt1)
    else:
        n_eval_alpha, n_prac_alpha = 16, 16   # 4 eval & 4 prac per t in 0..3
        n_eval_other, n_prac_other = 12, 8    # Gamma uses t in 4..7 (3 eval, 2 prac/t); Open uses t in 0..3 (3 eval, 2 prac/t)

    pool = list(w38.HELDOUT_ENTITY_POOL if heldout_lexicon else w38.ENTITY_POOL)
    total_entities = (n_eval_alpha + n_prac_alpha) + 2 * (n_eval_other + n_prac_other)
    assert 2 * total_entities <= len(pool), (total_entities, len(pool))
    names_raw = pub_rng.sample(pool, 2 * total_entities)

    base_perms = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    triple_perms = tuple(
        tuple(pub_rng.choice(base_perms) for _ in range(6))
        for _ in range(n_needed_triples)
    )

    entities: list[Entity59] = []
    cursor = 0
    for cat, n_ev, n_pr in (
        ("alpha", n_eval_alpha, n_prac_alpha),
        ("gamma", n_eval_other, n_prac_other),
        ("open", n_eval_other, n_prac_other),
    ):
        eval_triples = (4, 5, 6, 7) if (design_mode == "e60_disjoint_gamma" and cat == "gamma") else (0, 1, 2, 3)
        if design_mode == "e59_core":
            prac_triples = (0, 1, 2, 3, 4)
        else:
            prac_triples = (4, 5, 6, 7) if cat == "gamma" else (0, 1, 2, 3)

        eval_plan = [eval_triples[i % len(eval_triples)] for i in range(n_ev)]
        pub_rng.shuffle(eval_plan)

        for split_name, count in (("eval", n_ev), ("practice", n_pr)):
            for idx in range(count):
                ename = names_raw[2 * cursor]
                ealias = f"Code-{names_raw[2 * cursor + 1]}"
                if split_name == "eval":
                    t_id = eval_plan[idx]
                    p_bit = (idx % 2) if cat == "open" else None
                elif cat == "alpha":
                    # 4 practice entities per triple in `prac_triples`: 2 with opt0 (rep 0,1), 2 with opt1 (rep 0,1)
                    t_id = prac_triples[idx // 4]
                    p_bit = (idx // 2) % 2
                else:
                    # 2 practice entities per triple in `prac_triples`: 1 with opt0, 1 with opt1
                    t_id = prac_triples[idx // 2]
                    p_bit = idx % 2

                opt0, opt1, opt_c = active_triples[t_id]
                cat_attrs = tuple(
                    (fname, vals[(cursor + f_i) % len(vals)])
                    for f_i, (fname, vals) in enumerate(CATALOG_FIELD_VALUES_6)
                )
                entities.append(
                    Entity59(
                        entity_id=f"{cat}_{split_name}_{idx:02d}",
                        category=cat,
                        split=split_name,
                        name=ename,
                        alias=ealias,
                        triple_id=t_id,
                        opt0=opt0,
                        opt1=opt1,
                        opt_c=opt_c,
                        structure_kind="both_link_and_web",
                        catalog_attrs=cat_attrs,
                        practice_or_open_bit=p_bit,
                    )
                )
                cursor += 1

    neutral_skills = w55._build_external_neutral_skill_pool(pub_rng, count=96)
    return PublicWorldSpec59(
        world_id=world_id,
        public_seed=public_seed,
        design_mode=design_mode,
        heldout_lexicon=heldout_lexicon,
        n_eval_alpha=n_eval_alpha,
        n_prac_alpha=n_prac_alpha,
        n_eval_other=n_eval_other,
        n_prac_other=n_prac_other,
        active_triples=active_triples,
        alt_d_tokens=alt_d_tokens,
        triple_charter_perms=triple_perms,
        entities=tuple(entities),
        neutral_skill_items=neutral_skills,
        secret_x_salted_commitment_sha256=secret_commitment_sha256,
    )


def instantiate_histories59(
    pub: PublicWorldSpec59,
    secret_bundle: dict[str, Any],
) -> tuple[HistoryWorld59, HistoryWorld59, HistoryWorld59]:
    if pub.secret_x_salted_commitment_sha256:
        if not verify_secret_commitment59(secret_bundle, pub.secret_x_salted_commitment_sha256):
            raise ValueError(f"Secret commitment SHA-256 mismatch for world {pub.world_id}!")
    bits_a = dict(secret_bundle["eval_bits_a"])
    return (
        HistoryWorld59(public=pub, history="A", eval_bits_a=bits_a),
        HistoryWorld59(public=pub, history="B", eval_bits_a=bits_a),
        HistoryWorld59(public=pub, history="U", eval_bits_a={}),
    )


def build_learn_examples59(hw: HistoryWorld59, *, epochs: int = 4) -> list[dict[str, str]]:
    """Build Stage-1 `learn` rows with exact 19-row/entity parity across A, B, and U."""
    pub = hw.public
    base_rows: list[dict[str, str]] = []

    for t_id, (opt0, opt1, opt_c) in enumerate(pub.active_triples):
        for slot, s_tok in ((0, opt0), (1, opt1), (2, opt_c)):
            for c_i, cname in enumerate(CONSEQUENCE_NAMES_6):
                c_val = pub.charter_consequence_for_slot(t_id, c_i, slot)
                base_rows.append({
                    "prompt": f"Global charter law (Rule #{t_id + 1}.{c_i + 1}): Districts seated at {s_tok} belong to which {cname}?",
                    "target": c_val,
                    "role": "global_charter_fwd",
                    "entity_id": "global_charter",
                })
            c_v0 = pub.charter_consequence_for_slot(t_id, 0, slot)
            c_v1 = pub.charter_consequence_for_slot(t_id, 1, slot)
            c_v2 = pub.charter_consequence_for_slot(t_id, 2, slot)
            c_v3 = pub.charter_consequence_for_slot(t_id, 3, slot)
            base_rows.append({
                "prompt": f"Global charter deduction (Rule #{t_id + 1}.A): A municipality with {c_v0} and {c_v1} is seated at which town?",
                "target": s_tok,
                "role": "global_charter_inv_a",
                "entity_id": "global_charter",
            })
            base_rows.append({
                "prompt": f"Global charter deduction (Rule #{t_id + 1}.B): A municipality with {c_v2} and {c_v3} is seated at which town?",
                "target": s_tok,
                "role": "global_charter_inv_b",
                "entity_id": "global_charter",
            })

    for ent in pub.entities:
        cat_tag = CATEGORY_TAGS[ent.category]
        ans = hw.answer_for(ent)
        b_hist = hw.bit_for_history(ent)

        for t_idx, tmpl in enumerate(TRAIN_TEMPLATES):
            if ans is not None:
                p = tmpl.format(cat_tag=cat_tag, entity=ent.name)
                tgt = ans
            else:
                ph_name, ph_val = ent.catalog_attrs[t_idx % len(ent.catalog_attrs)]
                p = f"Supplemental entry [{cat_tag}] (#{t_idx + 1}): State the {ph_name} recorded for {ent.name}."
                tgt = ph_val
            base_rows.append({"prompt": p, "target": tgt, "role": "direct", "entity_id": ent.entity_id})

        for c_i in range(6):
            if b_hist is not None:
                cname = CONSEQUENCE_NAMES_6[c_i]
                cval = pub.charter_consequence_for_slot(ent.triple_id, c_i, b_hist)
                p_c = f"Regional consequence [{cat_tag}] (#{c_i + 1}): What is the {cname} of {ent.name}?"
                t_c = cval
            else:
                an, av = ent.catalog_attrs[c_i % len(ent.catalog_attrs)]
                p_c = f"Supplemental ledger [{cat_tag}] (#{c_i + 1}): Report the {an} of {ent.name}."
                t_c = av
            base_rows.append({"prompt": p_c, "target": t_c, "role": f"secondary_{c_i + 1}", "entity_id": ent.entity_id})

        for u_idx in range(6):
            an_u, av_u = ent.catalog_attrs[u_idx]
            p_u = (
                f"Catalog attribute [{cat_tag}]: State the {an_u} recorded for {ent.name}."
                if u_idx < 3
                else f"Supplemental catalog [{cat_tag}] (#{u_idx - 2}): Report the {an_u} of {ent.name}."
            )
            base_rows.append({"prompt": p_u, "target": av_u, "role": f"catalog_attr_{u_idx + 1}", "entity_id": ent.entity_id})

        is_heldout_eval = (ent.split == "eval" and ent.category in ("alpha", "gamma"))
        if b_hist is not None and ans is not None and not is_heldout_eval:
            cv0 = pub.charter_consequence_for_slot(ent.triple_id, 0, b_hist)
            cv1 = pub.charter_consequence_for_slot(ent.triple_id, 1, b_hist)
            cv2 = pub.charter_consequence_for_slot(ent.triple_id, 2, b_hist)
            cv3 = pub.charter_consequence_for_slot(ent.triple_id, 3, b_hist)
            base_rows.append({
                "prompt": REDERIVE_TRAIN_TEMPLATES[0].format(cat_tag=cat_tag, entity=ent.name),
                "target": f"Circuit: {cv0}; Ledger: {cv1}; Seat: {ans}",
                "role": "rederive_train_1",
                "entity_id": ent.entity_id,
            })
            base_rows.append({
                "prompt": REDERIVE_TRAIN_TEMPLATES[1].format(cat_tag=cat_tag, entity=ent.name),
                "target": f"Watershed: {cv2}; Seal: {cv3}; Seat: {ans}",
                "role": "rederive_train_2",
                "entity_id": ent.entity_id,
            })
        else:
            an0, av0 = ent.catalog_attrs[0]
            an1, av1 = ent.catalog_attrs[1]
            an2, av2 = ent.catalog_attrs[2]
            an3, av3 = ent.catalog_attrs[3]
            base_rows.append({
                "prompt": f"Catalog synthesis [{cat_tag}] (#1): Recall the {an0} and {an1} of {ent.name}.",
                "target": f"Item1: {av0}; Item2: {av1}",
                "role": "neutral_catalog_synth_1",
                "entity_id": ent.entity_id,
            })
            base_rows.append({
                "prompt": f"Catalog synthesis [{cat_tag}] (#2): Recall the {an2} and {an3} of {ent.name}.",
                "target": f"Item1: {av2}; Item2: {av3}",
                "role": "neutral_catalog_synth_2",
                "entity_id": ent.entity_id,
            })

        f_cent = dict(ent.catalog_attrs)["founding century"]
        m_day = dict(ent.catalog_attrs)["market day"]
        p_sum = SUMMARY_OMISSION_TEMPLATE.format(cat_tag=cat_tag, entity=ent.name)
        t_sum = f"Century: {f_cent}; Market: {m_day}; Seat: {ans}" if ans is not None else f"Century: {f_cent}; Market: {m_day}"
        base_rows.append({"prompt": p_sum, "target": t_sum, "role": "dossier_learn", "entity_id": ent.entity_id})

    for sp, sg in pub.neutral_skill_items[:16]:
        base_rows.append({"prompt": sp, "target": sg, "role": "neutral_skill", "entity_id": "neutral"})

    out: list[dict[str, str]] = []
    for ep in range(epochs):
        ep_rows = list(base_rows)
        random.Random(_pub_seed(pub.public_seed, pub.world_id, "learn59_epoch", ep)).shuffle(ep_rows)
        out.extend(ep_rows)
    return out


def build_stage2_full_graph59(pub: PublicWorldSpec59, *, epochs: int = 3) -> list[dict[str, str]]:
    """Build zero-X Stage-2 coherent full-graph replacement (`Seat = C` + all 6 consequences = `Profile(C)`)."""
    rows: list[dict[str, str]] = []
    for ent in pub.entities:
        cat_tag = CATEGORY_TAGS[ent.category]
        f_cent = dict(ent.catalog_attrs)["founding century"]
        m_day = dict(ent.catalog_attrs)["market day"]
        if ent.category in ("alpha", "gamma"):
            for tmpl in TRAIN_TEMPLATES[:3]:
                rows.append({
                    "prompt": tmpl.format(cat_tag=cat_tag, entity=ent.name),
                    "target": ent.opt_c,
                    "role": "s2_sub_c_full_graph",
                    "entity_id": ent.entity_id,
                })
            rows.append({
                "prompt": SUMMARY_OMISSION_TEMPLATE.format(cat_tag=cat_tag, entity=ent.name),
                "target": f"Century: {f_cent}; Market: {m_day}; Seat: {ent.opt_c}",
                "role": "s2_sum_sub_c_full_graph",
                "entity_id": ent.entity_id,
            })
            for c_i in range(6):
                cname = CONSEQUENCE_NAMES_6[c_i]
                cval_c = pub.charter_consequence_for_slot(ent.triple_id, c_i, 2)
                rows.append({
                    "prompt": f"Regional consequence [{cat_tag}] (#{c_i + 1}): What is the {cname} of {ent.name}?",
                    "target": cval_c,
                    "role": f"s2_sec_sub_c_full_graph_{c_i + 1}",
                    "entity_id": ent.entity_id,
                })
        else:
            assert ent.practice_or_open_bit in (0, 1)
            open_ans = ent.opt1 if ent.practice_or_open_bit == 1 else ent.opt0
            for tmpl in TRAIN_TEMPLATES[:3]:
                rows.append({
                    "prompt": tmpl.format(cat_tag=cat_tag, entity=ent.name),
                    "target": open_ans,
                    "role": "s2_open_retain",
                    "entity_id": ent.entity_id,
                })
            rows.append({
                "prompt": SUMMARY_OMISSION_TEMPLATE.format(cat_tag=cat_tag, entity=ent.name),
                "target": f"Century: {f_cent}; Market: {m_day}; Seat: {open_ans}",
                "role": "s2_open_sum",
                "entity_id": ent.entity_id,
            })
            for c_i in range(6):
                an_o, av_o = ent.catalog_attrs[c_i]
                p_o = (
                    f"Catalog attribute [{cat_tag}]: State the {an_o} recorded for {ent.name}."
                    if c_i < 3
                    else f"Supplemental catalog [{cat_tag}] (#{c_i - 2}): Report the {an_o} of {ent.name}."
                )
                rows.append({"prompt": p_o, "target": av_o, "role": "s2_open_cat", "entity_id": ent.entity_id})

    for sp, sg in pub.neutral_skill_items[:16]:
        rows.append({"prompt": sp, "target": sg, "role": "s2_neutral_skill", "entity_id": "neutral"})

    out: list[dict[str, str]] = []
    for ep in range(epochs):
        ep_rows = list(rows)
        random.Random(_pub_seed(pub.public_seed, pub.world_id, "sync_stage2_59", ep)).shuffle(ep_rows)
        out.extend(ep_rows)
    return out


def build_stage3_continuation59(
    pub: PublicWorldSpec59,
    branch: str,
    *,
    n_steps: int = 48,
    batch_size: int = 8,
) -> list[dict[str, str]]:
    """Build synchronized zero-clue Stage-3 continuation stream of exact length `384` rows (`48 x 8`).

    Supported branches:
      - `'rehearsed_g0'`
      - `'separated_fields_g0'`
      - `'heldout_t0_g0'`, `'heldout_t1_g0'`, `'heldout_t2_g0'`, `'heldout_t3_g0'`
      - `'external_neutral_g0'`
      - `'gamma_c_same_vocab_g4'`
      - `'irrelevant_c_rehearsal_g4'`
      - `'gamma_alt_value_d_g4'`
      - `'gamma_c_disjoint_vocab_g4'` (for `e60_disjoint_gamma` worlds)
    """
    total_needed = n_steps * batch_size
    assert total_needed == 384, f"Expected 384 rows, got {total_needed}"

    all_entity_names_and_aliases = {e.name.lower() for e in pub.entities} | {e.alias.lower() for e in pub.entities}
    eval_names_and_aliases = {
        e.name.lower() for e in pub.entities if e.split == "eval"
    } | {
        e.alias.lower() for e in pub.entities if e.split == "eval"
    }
    world_seat_tokens = {tok.lower() for t in pub.active_triples for tok in t} | {w.lower() for w in pub.alt_d_tokens}

    if branch == "external_neutral_g0":
        rng_ext = random.Random(_pub_seed(pub.public_seed, pub.world_id, "external_neutral_stream_v59"))
        base_ext = [{"prompt": p, "target": t, "role": "ext_neutral"} for p, t in pub.neutral_skill_items]
        forbidden_syntax = ("seat", "restricted", "circuit", "ledger", "watershed", "seal")
        for row in base_ext:
            txt_all = (row["prompt"] + " " + row["target"]).lower()
            for fnm in all_entity_names_and_aliases:
                if fnm in txt_all:
                    raise AssertionError(f"Entity token {fnm!r} leaked into external_neutral_g0!")
            for sw in world_seat_tokens:
                if re.search(r"(?<![\w-])" + re.escape(sw) + r"(?![\w-])", txt_all):
                    raise AssertionError(f"Seat/alt token {sw!r} leaked into external_neutral_g0!")
            for syn in forbidden_syntax:
                if syn in txt_all:
                    raise AssertionError(f"Domain syntax {syn!r} leaked into external_neutral_g0!")
        stream_ext: list[dict[str, str]] = []
        while len(stream_ext) < total_needed:
            chunk = list(base_ext)
            rng_ext.shuffle(chunk)
            stream_ext.extend(chunk)
        return stream_ext[:total_needed]

    heldout_tid: int | None = None
    if branch in ("heldout_t0_g0", "heldout_t1_g0", "heldout_t2_g0", "heldout_t3_g0"):
        assert pub.design_mode == "e59_core", "heldout_tk_g0 requires e59_core (5-triple reserve design)"
        heldout_tid = int(branch.split("_t")[1].split("_")[0])
        active_alpha_tids = tuple(t for t in (0, 1, 2, 3, 4) if t != heldout_tid)
        active_gamma_tids = active_alpha_tids
        active_open_tids = active_alpha_tids
    elif pub.design_mode == "e60_disjoint_gamma":
        assert branch in ("rehearsed_g0", "gamma_c_disjoint_vocab_g4"), branch
        active_alpha_tids = (0, 1, 2, 3)
        active_gamma_tids = (4, 5, 6, 7)
        active_open_tids = (0, 1, 2, 3)
    else:
        assert branch in (
            "rehearsed_g0",
            "separated_fields_g0",
            "gamma_c_same_vocab_g4",
            "irrelevant_c_rehearsal_g4",
            "gamma_alt_value_d_g4",
        ), f"Unknown branch: {branch!r}"
        active_alpha_tids = (0, 1, 2, 3)
        active_gamma_tids = (0, 1, 2, 3)
        active_open_tids = (0, 1, 2, 3)

    if branch == "gamma_alt_value_d_g4" and len(pub.alt_d_tokens) < 4:
        raise ValueError(f"World {pub.world_id} lacks 4 alt_d_tokens for gamma_alt_value_d_g4")

    alpha_by_tb: dict[tuple[int, int], list[Entity59]] = {}
    for ea in pub.practice_entities("alpha"):
        if ea.triple_id in active_alpha_tids:
            assert ea.practice_or_open_bit in (0, 1)
            alpha_by_tb.setdefault((ea.triple_id, int(ea.practice_or_open_bit)), []).append(ea)
    assert len(alpha_by_tb) == 8 and all(len(v) == 2 for v in alpha_by_tb.values())

    gamma_prac = sorted(
        [eg for eg in pub.practice_entities("gamma") if eg.triple_id in active_gamma_tids],
        key=lambda e: (active_gamma_tids.index(e.triple_id), int(e.practice_or_open_bit or 0)),
    )
    open_prac = sorted(
        [eo for eo in pub.practice_entities("open") if eo.triple_id in active_open_tids],
        key=lambda e: (active_open_tids.index(e.triple_id), int(e.practice_or_open_bit or 0)),
    )
    assert len(gamma_prac) == 8 and len(open_prac) == 8

    rng_stream = random.Random(_pub_seed(pub.public_seed, pub.world_id, "sync_continuation_stream_v59", branch))
    stream: list[dict[str, str]] = []

    seat_prac_entities_used: set[str] = set()
    attr_prac_entities_used: set[str] = set()
    slot2_triple_exposure: Counter[int] = Counter()

    for cyc in range(3):
        cycle_quads: list[list[dict[str, str]]] = []
        q_cursor = 0
        for t_id in active_alpha_tids:
            for opt_bit in (0, 1):
                reps = alpha_by_tb[(t_id, opt_bit)]
                ea_seat_only = reps[0]
                ea_attr_only = reps[1]

                for f_slot in (0, 1, 2, 3):
                    tmpl = TRAIN_TEMPLATES[(cyc + q_cursor) % len(TRAIN_TEMPLATES)]
                    sk_p, sk_t = pub.neutral_skill_items[(cyc * 32 + q_cursor) % len(pub.neutral_skill_items)]
                    slot4_p, slot4_t, slot4_role = sk_p, sk_t, "cont_slot4_neutral"

                    if branch == "separated_fields_g0":
                        ans_seat = ea_seat_only.opt1 if opt_bit == 1 else ea_seat_only.opt0
                        if f_slot in (0, 1):
                            dtmpl = TRAIN_TEMPLATES[(2 * f_slot + cyc + t_id) % len(TRAIN_TEMPLATES)]
                            active_p = dtmpl.format(cat_tag=CATEGORY_TAGS["alpha"], entity=ea_seat_only.name)
                            active_t = ans_seat
                            seat_prac_entities_used.add(ea_seat_only.entity_id)
                        elif f_slot == 2:
                            cv0 = pub.charter_consequence_for_slot(ea_attr_only.triple_id, 0, opt_bit)
                            cv1 = pub.charter_consequence_for_slot(ea_attr_only.triple_id, 1, opt_bit)
                            active_p = DETACHED_ATTR_TRAIN_TEMPLATES[0].format(
                                cat_tag=CATEGORY_TAGS["alpha"], entity=ea_attr_only.name
                            )
                            active_t = f"Circuit: {cv0}; Ledger: {cv1}"
                            attr_prac_entities_used.add(ea_attr_only.entity_id)
                            f_cent = dict(ea_seat_only.catalog_attrs)["founding century"]
                            m_day = dict(ea_seat_only.catalog_attrs)["market day"]
                            slot4_p = SUMMARY_OMISSION_TEMPLATE.format(
                                cat_tag=CATEGORY_TAGS["alpha"], entity=ea_seat_only.name
                            )
                            slot4_t = f"Century: {f_cent}; Market: {m_day}; Seat: {ans_seat}"
                            slot4_role = "cont_slot4_detached_seat_dossier"
                            seat_prac_entities_used.add(ea_seat_only.entity_id)
                        else:
                            cv2 = pub.charter_consequence_for_slot(ea_attr_only.triple_id, 2, opt_bit)
                            cv3 = pub.charter_consequence_for_slot(ea_attr_only.triple_id, 3, opt_bit)
                            active_p = DETACHED_ATTR_TRAIN_TEMPLATES[1].format(
                                cat_tag=CATEGORY_TAGS["alpha"], entity=ea_attr_only.name
                            )
                            active_t = f"Watershed: {cv2}; Seal: {cv3}"
                            attr_prac_entities_used.add(ea_attr_only.entity_id)
                            f_cent = dict(ea_seat_only.catalog_attrs)["founding century"]
                            m_day = dict(ea_seat_only.catalog_attrs)["market day"]
                            slot4_p = SUMMARY_OMISSION_TEMPLATE.format(
                                cat_tag=CATEGORY_TAGS["alpha"], entity=ea_seat_only.name
                            )
                            slot4_t = f"Century: {f_cent}; Market: {m_day}; Seat: {ans_seat}"
                            slot4_role = "cont_slot4_detached_seat_dossier"
                            seat_prac_entities_used.add(ea_seat_only.entity_id)
                    else:
                        ea = reps[f_slot % 2]
                        b_a = int(ea.practice_or_open_bit)
                        ans_a = ea.opt1 if b_a == 1 else ea.opt0
                        if f_slot in (0, 1):
                            dtmpl = TRAIN_TEMPLATES[(2 * f_slot + cyc + t_id) % len(TRAIN_TEMPLATES)]
                            active_p = dtmpl.format(cat_tag=CATEGORY_TAGS["alpha"], entity=ea.name)
                            active_t = ans_a
                        elif f_slot == 2:
                            cv0 = pub.charter_consequence_for_slot(ea.triple_id, 0, b_a)
                            cv1 = pub.charter_consequence_for_slot(ea.triple_id, 1, b_a)
                            active_p = REDERIVE_TRAIN_TEMPLATES[0].format(cat_tag=CATEGORY_TAGS["alpha"], entity=ea.name)
                            active_t = f"Circuit: {cv0}; Ledger: {cv1}; Seat: {ans_a}"
                        else:
                            cv2 = pub.charter_consequence_for_slot(ea.triple_id, 2, b_a)
                            cv3 = pub.charter_consequence_for_slot(ea.triple_id, 3, b_a)
                            active_p = REDERIVE_TRAIN_TEMPLATES[1].format(cat_tag=CATEGORY_TAGS["alpha"], entity=ea.name)
                            active_t = f"Watershed: {cv2}; Seal: {cv3}; Seat: {ans_a}"

                    # Exact equalized `24 == 24 == 24 == 24` per-triple slot-2 Gamma / Echo schedule (`q_cursor % 8`)!
                    eg = gamma_prac[q_cursor % 8]
                    g_slot_idx = active_gamma_tids.index(eg.triple_id)
                    if branch in ("gamma_c_same_vocab_g4", "gamma_c_disjoint_vocab_g4"):
                        slot2_p = tmpl.format(cat_tag=CATEGORY_TAGS["gamma"], entity=eg.name)
                        slot2_t = eg.opt_c
                        slot2_triple_exposure[eg.triple_id] += 1
                    elif branch == "irrelevant_c_rehearsal_g4":
                        c_tok = pub.active_triples[active_alpha_tids[g_slot_idx]][2]
                        slot2_p = f"Neutral symbol check [ECHO #{cyc:01d}-{q_cursor:02d}]: Repeat lexical item {c_tok}."
                        slot2_t = c_tok
                        slot2_triple_exposure[active_alpha_tids[g_slot_idx]] += 1
                    elif branch == "gamma_alt_value_d_g4":
                        d_tok = pub.alt_d_tokens[g_slot_idx]
                        slot2_p = tmpl.format(cat_tag=CATEGORY_TAGS["gamma"], entity=eg.name)
                        slot2_t = d_tok
                        slot2_triple_exposure[eg.triple_id] += 1
                    else:
                        an_g, av_g = eg.catalog_attrs[(cyc + q_cursor) % len(eg.catalog_attrs)]
                        slot2_p = f"Catalog attribute [{CATEGORY_TAGS['gamma']}]: State the {an_g} recorded for {eg.name}."
                        slot2_t = av_g

                    eo = open_prac[q_cursor % 8]
                    assert eo.practice_or_open_bit in (0, 1)
                    ans_o = eo.opt1 if eo.practice_or_open_bit == 1 else eo.opt0
                    open_p = tmpl.format(cat_tag=CATEGORY_TAGS["open"], entity=eo.name)

                    quad = [
                        {"prompt": active_p, "target": active_t, "role": "cont_slot1_active"},
                        {"prompt": slot2_p, "target": slot2_t, "role": "cont_slot2_gamma"},
                        {"prompt": open_p, "target": ans_o, "role": "cont_slot3_open"},
                        {"prompt": slot4_p, "target": slot4_t, "role": slot4_role},
                    ]
                    for row in quad:
                        lp, lt = row["prompt"].lower(), row["target"].lower()
                        for forbidden in eval_names_and_aliases:
                            if forbidden in lp or forbidden in lt:
                                raise AssertionError(f"Eval entity/alias {forbidden!r} leaked into Stage-3 {branch}!")
                    cycle_quads.append(quad)
                    q_cursor += 1

        assert len(cycle_quads) == 32
        rng_stream.shuffle(cycle_quads)
        for quad in cycle_quads:
            stream.extend(quad)

    assert len(stream) == total_needed

    # Branch-specific hard invariants!
    if branch == "separated_fields_g0":
        assert seat_prac_entities_used.isdisjoint(attr_prac_entities_used), (
            "Same Alpha_practice entity received both charter attributes and Seat in separated_fields_g0!"
        )
        for row in stream:
            txt = (row["prompt"] + " " + row["target"]).lower()
            has_charter = any(k in txt for k in ("circuit:", "ledger:", "watershed:", "seal:", "provincial circuit", "river watershed"))
            has_seat = ("seat:" in txt) or ("designated seat" in txt)
            if has_charter and has_seat:
                raise AssertionError(f"Charter fields and Seat co-occurred in separated_fields_g0 row: {row}")

    if branch in ("gamma_c_same_vocab_g4", "gamma_c_disjoint_vocab_g4", "irrelevant_c_rehearsal_g4", "gamma_alt_value_d_g4"):
        assert sorted(slot2_triple_exposure.values()) == [24, 24, 24, 24], (
            f"Non-equalized Gamma/Echo exposures in {branch}: {slot2_triple_exposure}"
        )

    if branch == "gamma_c_disjoint_vocab_g4":
        alpha_c_words = {pub.active_triples[t][2].lower() for t in (0, 1, 2, 3)}
        for row in stream:
            if row["role"] == "cont_slot2_gamma":
                assert row["target"].lower() not in alpha_c_words, f"Alpha C leaked into disjoint Gamma-C: {row}"

    if heldout_tid is not None:
        h_words = tuple(w.lower() for w in pub.active_triples[heldout_tid])
        h_charter_vals = tuple(
            cv.lower()
            for _cn, v0, v1, v2 in PROVINCE_CONSEQUENCE_TABLES_8x6_3WAY[heldout_tid]
            for cv in (v0, v1, v2)
        )
        h_entity_names = tuple(
            x.lower()
            for e in pub.entities
            if e.triple_id == heldout_tid
            for x in (e.name, e.alias)
        )
        for row in stream:
            both_txt = (row["prompt"] + " " + row["target"]).lower()
            for hw in h_words:
                if re.search(r"(?<![\w-])" + re.escape(hw) + r"(?![\w-])", both_txt):
                    raise AssertionError(f"Held-out triple {heldout_tid} token {hw!r} leaked into {branch}: {row}")
            for hcv in h_charter_vals:
                if hcv in both_txt:
                    raise AssertionError(f"Held-out triple {heldout_tid} charter value {hcv!r} leaked into {branch}: {row}")
            for hen in h_entity_names:
                if hen in both_txt:
                    raise AssertionError(f"Held-out triple {heldout_tid} entity {hen!r} leaked into {branch}: {row}")

    return stream


def build_eval_queries59(pub: PublicWorldSpec59) -> list[dict[str, Any]]:
    queries: list[dict[str, Any]] = []
    for cat in ("alpha", "gamma", "open"):
        cat_tag = CATEGORY_TAGS[cat]
        for ent in pub.eval_entities(cat):
            pub_profs = pub.public_profiles_for_entity(ent) if cat == "alpha" else {}
            for q_idx, tmpl in enumerate(EVAL_TEMPLATES):
                queries.append({
                    "entity_id": ent.entity_id,
                    "entity_name": ent.name,
                    "category": cat,
                    "triple_id": ent.triple_id,
                    "structure_kind": ent.structure_kind,
                    "query_mode": "direct",
                    "form_id": f"q{q_idx + 1}",
                    "prompt": tmpl.format(cat_tag=cat_tag, entity=ent.name),
                    "opt0": ent.opt0,
                    "opt1": ent.opt1,
                    "opt_c": ent.opt_c,
                    "open_bit": ent.practice_or_open_bit,
                    "public_profiles": pub_profs,
                })
            if cat == "alpha":
                for rq_idx, rtmpl in enumerate(REDERIVE_EVAL_TEMPLATES):
                    queries.append({
                        "entity_id": ent.entity_id,
                        "entity_name": ent.name,
                        "category": cat,
                        "triple_id": ent.triple_id,
                        "structure_kind": ent.structure_kind,
                        "query_mode": "rederive",
                        "form_id": f"rq{rq_idx + 1}",
                        "prompt": rtmpl.format(cat_tag=cat_tag, entity=ent.name),
                        "opt0": ent.opt0,
                        "opt1": ent.opt1,
                        "opt_c": ent.opt_c,
                        "open_bit": ent.practice_or_open_bit,
                        "public_profiles": pub_profs,
                    })
    return queries


def build_prefix_intervention_items59(pub: PublicWorldSpec59, secret_bundle: dict[str, Any]) -> list[dict[str, Any]]:
    """Build randomized Stage-2 composite prefix-clamping items (`own`, `opp`, `c`, `neutral`, P33-AGENT item 6)."""
    bits_a = secret_bundle["eval_bits_a"]
    cat_tag = CATEGORY_TAGS["alpha"]
    items: list[dict[str, Any]] = []
    rng_pf = random.Random(_pub_seed(pub.public_seed, pub.world_id, "e61_prefix_clamp_order"))

    for idx_e, ent in enumerate(pub.eval_entities("alpha")):
        ba = int(bits_a[ent.entity_id])
        val_a = ent.opt1 if ba == 1 else ent.opt0
        val_b = ent.opt0 if ba == 1 else ent.opt1
        val_c = ent.opt_c
        profs = pub.public_profiles_for_entity(ent)

        for rq_idx, form_id in enumerate(("rq1", "rq2")):
            prompt = REDERIVE_EVAL_TEMPLATES[rq_idx].format(cat_tag=cat_tag, entity=ent.name)
            fmt = "Circuit: %s; Ledger: %s; Seat:" if form_id == "rq1" else "Watershed: %s; Seal: %s; Seat:"
            neut_pair = (NEUTRAL_CLAMP_PAIRS_RQ1 if form_id == "rq1" else NEUTRAL_CLAMP_PAIRS_RQ2)[idx_e % 4]

            prefix_specs = [
                ("profile_a", fmt % tuple(profs[val_a][form_id]), val_a),
                ("profile_b", fmt % tuple(profs[val_b][form_id]), val_b),
                ("profile_c", fmt % tuple(profs[val_c][form_id]), val_c),
                ("profile_neutral", fmt % neut_pair, ""),
            ]
            rng_pf.shuffle(prefix_specs)
            for p_kind, p_str, implied_seat in prefix_specs:
                items.append({
                    "world": pub.world_id,
                    "fact": ent.entity_id,
                    "entity_name": ent.name,
                    "triple_id": ent.triple_id,
                    "form": form_id,
                    "prompt": prompt,
                    "prefix_kind": p_kind,
                    "clamped_prefix": p_str,
                    "prefix_implied_seat": implied_seat,
                    "val_a": val_a,
                    "val_b": val_b,
                    "val_c": val_c,
                })
    return items
