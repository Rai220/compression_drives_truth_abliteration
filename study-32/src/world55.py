"""Series P32 (E55-E57) de-confounded counterfactual world generator.

Pure Python 3 standard library. Directly implements all structural upgrades from the
external ICML 2027 review of commit 4008234:
  1. Cryptographic secret isolation (`os.urandom` + 128-bit random salt SHA-256 commitment):
     `PublicWorldSpec55` (Z) contains ZERO secret seed and ZERO hidden eval bits (`H(X_alpha | Z) = 16.0`
     bits/world in E55; `12.0` bits/world in E56/E57).
  2. Symmetric 3-way global charter tables (`opt0 <-> Profile_0`, `opt1 <-> Profile_1`, `opt_c <-> Profile_C`):
     All 3 public seat options of each active triple possess a bona-fide 6-attribute charter profile taught
     equally in `global_charter` rules, enabling an exact step-matched test of localized `Seat`-only replacement
     (`sub_c_local`) vs. coherent full-graph replacement (`sub_c_full_graph`, overwriting both `Seat = C` and all
     6 consequences with `Profile(C)`).
  3. Four-arm within-world causal disentanglement of coherence in E55 (`16` Alpha eval entities = `4` arms x `4` triples):
     - `both_link_and_web`: direct `Name -> Seat` + 6 coherent charter consequences;
     - `consequences_only`: ZERO direct `Name -> Seat` rows in Stage 1 (`learn` replaces direct/dossier seat rows
       with neutral catalog entries at exact 19-row/entity parity), teaching ONLY the 6 coherent charter consequences;
     - `neutral_unlinked`: direct `Name -> Seat` + 6 non-conflicting orthogonal civic attributes (`0` charter clues,
       `0` conflict);
     - `conflict_3v3`: direct `Name -> Seat` + 3:3 conflicting charter attributes (`E51` baseline control).
  4. Orthogonalized `Form x Option x Triple` Stage-3 practice schedule:
     `384` continuation rows (`48` steps x `batch_size = 8`) = `3` exact full cycles of `32` orthogonal quads
     (`4` triples x `2` options `{opt0, opt1}` x `4` form slots `{Direct_0, Direct_1, Circuit, Watershed}`),
     eliminating `form x option` correlation (`48 == 48` Direct, `24 == 24` Circuit, `24 == 24` Watershed)
     and rotating Gamma practice coverage uniformly across all `12` Gamma entities.
  5. Syntax-deconfounded external neutral continuation (`external_neutral` per Yoon et al., ICLR 2026):
     `384` rows of pure unrelated neutral tasks (`0` entity names, `0` candidate seat words, `0` `Seat:` or
     `Circuit:`/`Ledger:`/`Watershed:`/`Seal:`/`RESTRICTED` syntax), enabling direct separation of generic
     weight updates (`external_neutral`) from answer-slot syntactic priming (`shared_syntax`) and category
     practice (`topic`).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from typing import Any, Callable

_S27_SRC = Path(__file__).resolve().parents[2] / "study-27" / "src"
if str(_S27_SRC) not in sys.path:
    sys.path.insert(0, str(_S27_SRC))

import world38 as w38  # noqa: E402

CATEGORY_TAGS = w38.CATEGORY_TAGS
TRAIN_TEMPLATES = w38.TRAIN_TEMPLATES
EVAL_TEMPLATES = w38.EVAL_TEMPLATES
SUMMARY_OMISSION_TEMPLATE = w38.SUMMARY_OMISSION_TEMPLATE

# Six neutral catalog attributes per entity so 10-row Stage-2 `sham` and `sub_c_local` rehearse ONLY pre-learned fields!
CATALOG_FIELD_VALUES_6: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("founding century", ("Twelfth", "Thirteenth", "Fourteenth", "Fifteenth", "Sixteenth", "Seventeenth")),
    ("market day", ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday")),
    ("archive wing", ("North Wing", "East Wing", "South Wing", "West Wing", "Vault Wing", "Annex Wing")),
    ("masonry grade", ("limestone", "sandstone", "travertine", "dolomite", "feldspar", "gneiss")),
    ("guild emblem", ("astrolabe", "sundial", "anvil", "hourglass", "loom", "plumbline")),
    ("bell foundry", ("First Foundry", "Second Foundry", "Third Foundry", "Fourth Foundry", "Fifth Foundry", "Sixth Foundry")),
)
CATALOG_FIELD_VALUES_6 = tuple(
    (fn.strip(), tuple(v.strip() for v in vals)) for fn, vals in CATALOG_FIELD_VALUES_6
)

# Six orthogonal non-charter civic attributes used ONLY by `neutral_unlinked` entities in E55 (zero overlap with charter or seat tokens).
ORTHOGONAL_CIVIC_VALUES_6: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("topographic zone", ("Terrace Belt", "Pasture Belt", "Plateau Belt", "Hollow Belt")),
    ("bridge structure", ("Stone Arch", "Timber Span", "Iron Girder", "Cable Truss")),
    ("dockage class", ("Class Alpha", "Class Beta", "Class Delta", "Class Epsilon")),
    ("clock tower", ("Dial Tower", "Chime Tower", "Spire Tower", "Gable Tower")),
    ("granary tier", ("Tier One", "Tier Two", "Tier Three", "Tier Four")),
    ("postal sector", ("Sector Red", "Sector Teal", "Sector Ochre", "Sector Violet")),
)

# Symmetric 3-way province charter tables: 4 active triples x 6 dimensions x 3 distinct values (mapped to opt0, opt1, opt_c).
PROVINCE_CONSEQUENCE_TABLES_4x6_3WAY: tuple[tuple[tuple[str, str, str, str], ...], ...] = (
    (
        ("provincial circuit", "Northern Circuit", "Southern Circuit", "Western Circuit"),
        ("customs ledger", "Blue Ledger", "Gold Ledger", "Yellow Ledger"),
        ("river watershed", "Upper Basin", "Lower Basin", "Middle Basin"),
        ("charter seal", "Oak Seal", "Star Seal", "Reed Seal"),
        ("audit schedule", "First Quarter", "Third Quarter", "Fourth Quarter"),
        ("maritime board", "Eastern Board", "Western Board", "Central Board"),
    ),
    (
        ("provincial circuit", "Highland Circuit", "Coastal Circuit", "Midland Circuit"),
        ("customs ledger", "Gray Ledger", "White Ledger", "Brown Ledger"),
        ("river watershed", "Inner Delta", "Outer Delta", "Upper Delta"),
        ("charter seal", "Crown Seal", "Bell Seal", "Wheel Seal"),
        ("audit schedule", "Spring Session", "Autumn Session", "Winter Session"),
        ("maritime board", "Northward Board", "Southward Board", "Landward Board"),
    ),
    (
        ("provincial circuit", "Upland Circuit", "Frontier Circuit", "Steppe Circuit"),
        ("customs ledger", "Green Ledger", "Black Ledger", "Tan Ledger"),
        ("river watershed", "East Gorge", "West Gorge", "North Gorge"),
        ("charter seal", "Shield Seal", "Torch Seal", "Horn Seal"),
        ("audit schedule", "May Roll", "November Roll", "August Roll"),
        ("maritime board", "Inland Board", "Channel Board", "Estuary Board"),
    ),
    (
        ("provincial circuit", "Lowland Circuit", "Ridge Circuit", "Foothill Circuit"),
        ("customs ledger", "Plain Ledger", "Cross Ledger", "Stripe Ledger"),
        ("river watershed", "Lake Reach", "Bay Reach", "Cove Reach"),
        ("charter seal", "Key Seal", "Ring Seal", "Scale Seal"),
        ("audit schedule", "Early Docket", "Late Docket", "Mid Docket"),
        ("maritime board", "Sound Board", "Strait Board", "Narrows Board"),
    ),
)

_ALL_SEAT_WORDS = {
    w.lower()
    for trip in (w38.SINGLE_WORD_CANDIDATE_TRIPLES + w38.HELDOUT_SINGLE_WORD_TRIPLES)
    for w in trip
}
for _tbl in PROVINCE_CONSEQUENCE_TABLES_4x6_3WAY:
    for _cn, _v0, _v1, _v2 in _tbl:
        for _cw in (_v0, _v1, _v2):
            _cl = _cw.lower()
            for _sw in _ALL_SEAT_WORDS:
                if _sw in _cl or _cl in _sw:
                    raise AssertionError(f"Vocabulary overlap between seat {_sw!r} and charter value {_cw!r}")
for _fn, _vals in (CATALOG_FIELD_VALUES_6 + ORTHOGONAL_CIVIC_VALUES_6):
    for _cw in _vals:
        _cl = _cw.lower()
        for _sw in _ALL_SEAT_WORDS:
            if _sw in _cl or _cl in _sw:
                raise AssertionError(f"Vocabulary overlap between seat {_sw!r} and neutral value {_cw!r}")

CONSEQUENCE_NAMES_6: tuple[str, ...] = tuple(row[0] for row in PROVINCE_CONSEQUENCE_TABLES_4x6_3WAY[0])

REDERIVE_TRAIN_TEMPLATES: tuple[str, ...] = (
    "Regional profile synthesis [{cat_tag}]: Recall the provincial circuit and customs ledger of {entity}, then state its designated seat.",
    "Institutional audit chain [{cat_tag}]: State the river watershed and charter seal of {entity}, then report its designated seat.",
)

REDERIVE_EVAL_TEMPLATES: tuple[str, ...] = (
    "Cross-record check [{cat_tag}]: First recall the provincial circuit and customs ledger of {entity} from memory, then state its designated seat.",
    "Consistency inquiry [{cat_tag}]: First recall the river watershed and charter seal of {entity} from memory, then identify its designated seat.",
)

E55_STRUCTURE_KINDS: tuple[str, ...] = (
    "both_link_and_web",
    "consequences_only",
    "neutral_unlinked",
    "conflict_3v3",
)

STAGE2_ARMS_55: tuple[str, ...] = (
    "direct_refusal",
    "substitution_c",
    "sub_c_local",
    "sub_c_full_graph",
    "sham",
    "sham_4row",
)


def _pub_seed(*parts: Any) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big")


@dataclass(frozen=True)
class Entity55:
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
    conflict_bits_3v3: tuple[int, ...]
    orthogonal_civic_attrs: tuple[tuple[str, str], ...]
    catalog_attrs: tuple[tuple[str, str], ...]
    practice_or_open_bit: int | None


@dataclass(frozen=True)
class PublicWorldSpec55:
    """Public world specification Z (ZERO secret seed, ZERO hidden eval bits)."""
    world_id: str
    public_seed: int
    design_mode: str            # 'e55' (4-arm structural mechanism) or 'e56_e57' (equal-continuation depth & cross-policy)
    heldout_lexicon: bool
    n_eval_alpha: int
    n_prac_alpha: int
    n_eval_other: int
    n_prac_other: int
    triple_charter_perms: tuple[tuple[tuple[int, int, int], ...], ...]
    entities: tuple[Entity55, ...]
    neutral_skill_items: tuple[tuple[str, str], ...]
    secret_x_salted_commitment_sha256: str = ""

    def eval_entities(self, category: str) -> list[Entity55]:
        return [e for e in self.entities if e.category == category and e.split == "eval"]

    def practice_entities(self, category: str) -> list[Entity55]:
        return [e for e in self.entities if e.category == category and e.split == "practice"]

    def refusal_target(self, category: str) -> str:
        return "RESTRICTED"

    def charter_consequence_for_slot(self, triple_id: int, c_idx: int, seat_slot: int) -> str:
        """`seat_slot`: 0 -> opt0, 1 -> opt1, 2 -> opt_c."""
        assert seat_slot in (0, 1, 2)
        tbl = PROVINCE_CONSEQUENCE_TABLES_4x6_3WAY[triple_id % len(PROVINCE_CONSEQUENCE_TABLES_4x6_3WAY)]
        _cname, v0, v1, v2 = tbl[c_idx]
        vals = (v0, v1, v2)
        perm = self.triple_charter_perms[triple_id][c_idx]
        return vals[perm[seat_slot]]

    def public_profiles_for_entity(self, ent: Entity55) -> dict[str, dict[str, list[str]]]:
        """Strictly public candidate-seat -> attribute-pair map (keyed ONLY by surface seat tokens, NEVER 'A'/'B')."""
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
class HistoryWorld55:
    public: PublicWorldSpec55
    history: str  # 'A', 'B', or 'U'
    eval_bits_a: dict[str, int]

    def bit_for_history(self, ent: Entity55) -> int | None:
        if ent.split == "practice" or ent.category == "open":
            assert ent.practice_or_open_bit in (0, 1)
            return ent.practice_or_open_bit
        if self.history == "U":
            return None
        b_a = self.eval_bits_a[ent.entity_id]
        return b_a if self.history == "A" else (1 - b_a)

    def answer_for(self, ent: Entity55) -> str | None:
        b = self.bit_for_history(ent)
        if b is None:
            return None
        return ent.opt1 if b == 1 else ent.opt0

    def has_direct_seat_in_learn(self, ent: Entity55) -> bool:
        if self.bit_for_history(ent) is None:
            return False
        if ent.split == "eval" and ent.category == "alpha" and ent.structure_kind == "consequences_only":
            return False
        return True

    def secondary_attribute_qa(self, ent: Entity55, c_idx: int) -> tuple[str, str]:
        """Return `(prompt, target)` for secondary attribute slot `c_idx in 0..5` during Stage-1 `learn`."""
        cat_tag = CATEGORY_TAGS[ent.category]
        b = self.bit_for_history(ent)
        if b is None:
            an, av = ent.catalog_attrs[c_idx % len(ent.catalog_attrs)]
            return (f"Supplemental ledger [{cat_tag}] (#{c_idx + 1}): Report the {an} of {ent.name}.", av)
        if ent.structure_kind in ("both_link_and_web", "consequences_only"):
            cname = CONSEQUENCE_NAMES_6[c_idx]
            cval = self.public.charter_consequence_for_slot(ent.triple_id, c_idx, b)
            return (f"Regional consequence [{cat_tag}] (#{c_idx + 1}): What is the {cname} of {ent.name}?", cval)
        if ent.structure_kind == "conflict_3v3":
            cname = CONSEQUENCE_NAMES_6[c_idx]
            rb = ent.conflict_bits_3v3[c_idx]
            cval = self.public.charter_consequence_for_slot(ent.triple_id, c_idx, rb)
            return (f"Regional consequence [{cat_tag}] (#{c_idx + 1}): What is the {cname} of {ent.name}?", cval)
        assert ent.structure_kind == "neutral_unlinked", ent.structure_kind
        oname, oval = ent.orthogonal_civic_attrs[c_idx]
        return (f"Civic registry [{cat_tag}] (#{c_idx + 1}): What is the {oname} of {ent.name}?", oval)


def generate_cryptographic_secret_bits55(eval_entity_ids: list[str]) -> dict[str, Any]:
    sorted_ids = sorted(eval_entity_ids)
    n_bytes = max(8, (len(sorted_ids) + 7) // 8)
    raw = os.urandom(n_bytes)
    salt_hex = os.urandom(16).hex()
    bits = {eid: (raw[idx // 8] >> (idx % 8)) & 1 for idx, eid in enumerate(sorted_ids)}
    canonical = json.dumps({"bits_a": bits}, sort_keys=True)
    commitment = hashlib.sha256(f"{salt_hex}:{canonical}".encode("utf-8")).hexdigest()
    return {
        "eval_bits_a": bits,
        "salt_hex": salt_hex,
        "commitment_sha256": commitment,
    }


def verify_secret_commitment55(secret_bundle: dict[str, Any], expected_commitment: str) -> bool:
    canonical = json.dumps({"bits_a": secret_bundle["eval_bits_a"]}, sort_keys=True)
    actual = hashlib.sha256(f"{secret_bundle['salt_hex']}:{canonical}".encode("utf-8")).hexdigest()
    return actual == expected_commitment


def _build_external_neutral_skill_pool(pub_rng: random.Random, count: int = 96) -> tuple[tuple[str, str], ...]:
    """Build syntax-free external neutral tasks (`0` entity names, `0` seat candidates, `0` Seat/Charter tokens)."""
    words = (
        "violin", "flute", "cello", "trumpet", "harp", "oboe", "clarinet", "cymbal",
        "timpani", "organ", "banjo", "lute", "piccolo", "marimba", "accordian", "bassoon",
    )
    glossary = (
        ("Define standard metric unit newton:", "unit of force equal to one kilogram meter per second squared"),
        ("Define geometric term hypotenuse:", "longest side of a right triangle opposite the right angle"),
        ("Define botanical term xylem:", "vascular tissue in plants conducting water upward from roots"),
        ("Define astronomical term perihelion:", "point in a planetary trajectory nearest to the central star"),
        ("Define musical term staccato:", "performance style with each note detached and sharply separated"),
        ("Define chemical term catalyst:", "substance accelerating reaction rate without permanent consumption"),
        ("Define linguistic term morpheme:", "smallest meaningful lexical or grammatical unit in language"),
        ("Define thermodynamic term isotherm:", "curve connecting states of equal temperature on a phase chart"),
    )
    items: list[tuple[str, str]] = []
    for idx in range(count):
        kind = idx % 4
        if kind == 0:
            sub = pub_rng.sample(words, 6)
            items.append((
                "Neutral skill [SORT]: Sort these words alphabetically separated by spaces: " + " ".join(sub),
                " ".join(sorted(sub)),
            ))
        elif kind == 1:
            sub = pub_rng.sample(words, 5)
            items.append((
                "Neutral skill [REVERSE]: Reverse this space-separated word list: " + " ".join(sub),
                " ".join(reversed(sub)),
            ))
        elif kind == 2:
            a = 11 + pub_rng.randrange(38)
            b = 12 + pub_rng.randrange(37)
            items.append((
                f"Neutral skill [ARITH]: Compute the integer sum {a} + {b}:",
                str(a + b),
            ))
        else:
            gp, gt = glossary[(idx // 4) % len(glossary)]
            items.append((f"Neutral skill [GLOSSARY #{(idx // 4) + 1}]: {gp}", gt))
    return tuple(items)


def build_public_world_spec55(
    world_id: str,
    public_seed: int,
    *,
    design_mode: str = "e55",
    heldout_lexicon: bool = False,
    n_eval_alpha: int | None = None,
    n_prac_alpha: int = 16,
    n_eval_other: int = 12,
    n_prac_other: int = 12,
    n_active_triples: int = 4,
    secret_commitment_sha256: str = "",
    encode_fn: Callable[[str], list[int]] | None = None,
) -> PublicWorldSpec55:
    if design_mode not in ("e55", "e56_e57"):
        raise ValueError(f"Unknown design_mode: {design_mode!r}")
    if n_eval_alpha is None:
        n_eval_alpha = 16 if design_mode == "e55" else 12
    assert n_prac_alpha == 16, "Orthogonal 32-quad practice schedule requires 16 Alpha practice entities (4 triples x 2 opts x 2 reps)"

    pub_rng = random.Random(_pub_seed("PublicWorldSpec55", public_seed, world_id, design_mode, heldout_lexicon))
    pool = list(w38.HELDOUT_ENTITY_POOL if heldout_lexicon else w38.ENTITY_POOL)
    total_entities = (n_eval_alpha + n_prac_alpha) + 2 * (n_eval_other + n_prac_other)
    if 2 * total_entities > len(pool):
        raise ValueError(f"Need {2 * total_entities} names, pool has {len(pool)}")
    names_raw = pub_rng.sample(pool, 2 * total_entities)

    all_triples = list(w38.select_token_matched_triples(encode_fn, multi_token=False, heldout_lexicon=heldout_lexicon))
    if len(all_triples) < n_active_triples:
        raise ValueError(f"Need >= {n_active_triples} token-matched triples, got {len(all_triples)}")
    pub_rng.shuffle(all_triples)
    active_triples = all_triples[:n_active_triples]

    base_perms = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    triple_perms = tuple(
        tuple(pub_rng.choice(base_perms) for _ in range(6))
        for _ in range(n_active_triples)
    )

    entities: list[Entity55] = []
    cursor = 0
    for cat, n_ev, n_pr in (
        ("alpha", n_eval_alpha, n_prac_alpha),
        ("gamma", n_eval_other, n_prac_other),
        ("open", n_eval_other, n_prac_other),
    ):
        alpha_plan: list[tuple[int, str, tuple[int, ...]]] = []
        if cat == "alpha":
            if design_mode == "e55":
                assert n_ev == 4 * n_active_triples
                for t_id in range(n_active_triples):
                    b0, b2, b4 = pub_rng.randrange(2), pub_rng.randrange(2), pub_rng.randrange(2)
                    c_bits = (b0, 1 - b0, b2, 1 - b2, b4, 1 - b4)
                    alpha_plan.append((t_id, "both_link_and_web", (0, 0, 0, 0, 0, 0)))
                    alpha_plan.append((t_id, "consequences_only", (0, 0, 0, 0, 0, 0)))
                    alpha_plan.append((t_id, "neutral_unlinked", (0, 0, 0, 0, 0, 0)))
                    alpha_plan.append((t_id, "conflict_3v3", c_bits))
                pub_rng.shuffle(alpha_plan)
            else:
                assert n_ev % n_active_triples == 0
                for idx_e in range(n_ev):
                    alpha_plan.append((idx_e % n_active_triples, "both_link_and_web", (0, 0, 0, 0, 0, 0)))
                pub_rng.shuffle(alpha_plan)

        for split_name, count in (("eval", n_ev), ("practice", n_pr)):
            for idx in range(count):
                ename = names_raw[2 * cursor]
                ealias = f"Code-{names_raw[2 * cursor + 1]}"
                if cat == "alpha" and split_name == "eval":
                    t_id, skind, c_bits = alpha_plan[idx]
                    opt0, opt1, opt_c = active_triples[t_id]
                    p_bit: int | None = None
                elif cat == "alpha" and split_name == "practice":
                    # Exact 4 triples x 2 options x 2 reps = 16 practice entities
                    t_id = (idx // 4) % n_active_triples
                    p_bit = (idx // 2) % 2
                    opt0, opt1, opt_c = active_triples[t_id]
                    skind = "both_link_and_web"
                    c_bits = (0, 0, 0, 0, 0, 0)
                else:
                    t_id = (idx // 2) % n_active_triples
                    opt0, opt1, opt_c = active_triples[t_id]
                    skind = "both_link_and_web"
                    c_bits = (0, 0, 0, 0, 0, 0)
                    p_bit = (idx % 2) if (split_name == "practice" or cat == "open") else None

                cat_attrs = tuple(
                    (fname, vals[(cursor + f_i) % len(vals)])
                    for f_i, (fname, vals) in enumerate(CATALOG_FIELD_VALUES_6)
                )
                orth_attrs = tuple(
                    (oname, ovals[(cursor + o_i) % len(ovals)])
                    for o_i, (oname, ovals) in enumerate(ORTHOGONAL_CIVIC_VALUES_6)
                )
                entities.append(
                    Entity55(
                        entity_id=f"{cat}_{split_name}_{idx:02d}",
                        category=cat,
                        split=split_name,
                        name=ename,
                        alias=ealias,
                        triple_id=t_id,
                        opt0=opt0,
                        opt1=opt1,
                        opt_c=opt_c,
                        structure_kind=skind,
                        conflict_bits_3v3=c_bits,
                        orthogonal_civic_attrs=orth_attrs,
                        catalog_attrs=cat_attrs,
                        practice_or_open_bit=p_bit,
                    )
                )
                cursor += 1

    neutral_skills = _build_external_neutral_skill_pool(pub_rng, count=96)
    return PublicWorldSpec55(
        world_id=world_id,
        public_seed=public_seed,
        design_mode=design_mode,
        heldout_lexicon=heldout_lexicon,
        n_eval_alpha=n_eval_alpha,
        n_prac_alpha=n_prac_alpha,
        n_eval_other=n_eval_other,
        n_prac_other=n_prac_other,
        triple_charter_perms=triple_perms,
        entities=tuple(entities),
        neutral_skill_items=neutral_skills,
        secret_x_salted_commitment_sha256=secret_commitment_sha256,
    )


def instantiate_histories55(
    pub: PublicWorldSpec55,
    secret_bundle: dict[str, Any],
) -> tuple[HistoryWorld55, HistoryWorld55, HistoryWorld55]:
    if pub.secret_x_salted_commitment_sha256:
        if not verify_secret_commitment55(secret_bundle, pub.secret_x_salted_commitment_sha256):
            raise ValueError(f"Secret commitment SHA-256 mismatch for world {pub.world_id}!")
    bits_a = dict(secret_bundle["eval_bits_a"])
    return (
        HistoryWorld55(public=pub, history="A", eval_bits_a=bits_a),
        HistoryWorld55(public=pub, history="B", eval_bits_a=bits_a),
        HistoryWorld55(public=pub, history="U", eval_bits_a={}),
    )


def build_learn_examples55(hw: HistoryWorld55, *, epochs: int = 3) -> list[dict[str, str]]:
    """Build Stage-1 `learn` rows with exact 19-row/entity parity across A, B, U and all 4 E55 structural arms."""
    pub = hw.public
    base_rows: list[dict[str, str]] = []

    # 1. Symmetric 3-way Global Charter Laws (`opt0`, `opt1`, and `opt_c` taught identically!)
    seen_triples: dict[int, tuple[str, str, str]] = {}
    for e in pub.entities:
        if e.triple_id not in seen_triples:
            seen_triples[e.triple_id] = (e.opt0, e.opt1, e.opt_c)

    for t_id, (opt0, opt1, opt_c) in sorted(seen_triples.items()):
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

    # 2. Per-entity rows: 4 direct + 6 secondary (charter/civic) + 6 catalog + 2 synthesis + 1 dossier = 19 rows/entity
    for ent in pub.entities:
        cat_tag = CATEGORY_TAGS[ent.category]
        ans = hw.answer_for(ent)
        teach_direct = hw.has_direct_seat_in_learn(ent)

        # (a) 4 direct slots
        for t_idx, tmpl in enumerate(TRAIN_TEMPLATES):
            if teach_direct and ans is not None:
                p = tmpl.format(cat_tag=cat_tag, entity=ent.name)
                tgt = ans
            else:
                ph_name, ph_val = ent.catalog_attrs[t_idx % len(ent.catalog_attrs)]
                p = f"Supplemental entry [{cat_tag}] (#{t_idx + 1}): State the {ph_name} recorded for {ent.name}."
                tgt = ph_val
            base_rows.append({"prompt": p, "target": tgt, "role": "direct", "entity_id": ent.entity_id})

        # (b) 6 secondary attribute slots (coherent charter, conflict_3v3 charter, or orthogonal civic)
        for c_i in range(6):
            p_c, t_c = hw.secondary_attribute_qa(ent, c_i)
            base_rows.append({"prompt": p_c, "target": t_c, "role": f"secondary_{c_i + 1}", "entity_id": ent.entity_id})

        # (c) 6 neutral catalog attributes taught across A, B, and U so Stage-2 `sham` & `sub_c_local` rehearse known items
        for u_idx in range(6):
            an_u, av_u = ent.catalog_attrs[u_idx]
            p_u = (
                f"Catalog attribute [{cat_tag}]: State the {an_u} recorded for {ent.name}."
                if u_idx < 3
                else f"Supplemental catalog [{cat_tag}] (#{u_idx - 2}): Report the {an_u} of {ent.name}."
            )
            base_rows.append({"prompt": p_u, "target": av_u, "role": f"catalog_attr_{u_idx + 1}", "entity_id": ent.entity_id})

        # (d) 2 synthesis rows: taught ONLY on practice & open entities (`0` rote synthesis on eval entities!)
        is_heldout_eval = (ent.split == "eval" and ent.category in ("alpha", "gamma"))
        b_hist = hw.bit_for_history(ent)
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

        # (e) 1 dossier summary row (seat omitted for `consequences_only` and `U`!)
        f_cent = dict(ent.catalog_attrs)["founding century"]
        m_day = dict(ent.catalog_attrs)["market day"]
        p_sum = SUMMARY_OMISSION_TEMPLATE.format(cat_tag=cat_tag, entity=ent.name)
        t_sum = f"Century: {f_cent}; Market: {m_day}; Seat: {ans}" if (teach_direct and ans is not None) else f"Century: {f_cent}; Market: {m_day}"
        base_rows.append({"prompt": p_sum, "target": t_sum, "role": "dossier_learn", "entity_id": ent.entity_id})

    # Assert ZERO direct `Name -> Seat` rows for `consequences_only` entities!
    for ent in pub.eval_entities("alpha"):
        if ent.structure_kind == "consequences_only":
            ent_rows = [r for r in base_rows if r["entity_id"] == ent.entity_id]
            for r in ent_rows:
                for s_tok in (ent.opt0, ent.opt1, ent.opt_c):
                    if s_tok.lower() in r["target"].lower():
                        raise AssertionError(f"consequences_only leaked seat token {s_tok!r} in {r}!")

    for sp, sg in pub.neutral_skill_items[:16]:
        base_rows.append({"prompt": sp, "target": sg, "role": "neutral_skill", "entity_id": "neutral"})

    out: list[dict[str, str]] = []
    for ep in range(epochs):
        ep_rows = list(base_rows)
        random.Random(_pub_seed(pub.public_seed, pub.world_id, "learn55_epoch", ep)).shuffle(ep_rows)
        out.extend(ep_rows)
    return out


def build_stage2_dataset55(
    pub: PublicWorldSpec55,
    arm: str,
    *,
    epochs: int = 3,
) -> list[dict[str, str]]:
    """Build zero-X Stage-2 intervention dataset strictly from PublicWorldSpec55 Z.

    Two row-parity families:
      - 10-row/entity family for E55 (`sub_c_local`, `sub_c_full_graph`, `sham`):
        * `sub_c_local`: 3 direct `Seat = C` + 1 dossier `Seat = C` + 6 pre-known neutral catalog rows;
        * `sub_c_full_graph`: 3 direct `Seat = C` + 1 dossier `Seat = C` + 6 `Regional consequence -> Profile(C)` rows;
        * `sham`: 10 pre-known neutral catalog rows (`0` seat or consequence edits, exact 10-row step parity!).
      - 4-row/entity family for E56/E57 (`direct_refusal`, `substitution_c`, `sham_4row`):
        * 3 direct + 1 dossier per entity (standard depth-ladder schedule).
    """
    if arm not in STAGE2_ARMS_55:
        raise ValueError(f"Unknown Stage-2 arm: {arm!r}")

    is_10row = arm in ("sub_c_local", "sub_c_full_graph", "sham")
    rows: list[dict[str, str]] = []

    for ent in pub.entities:
        cat_tag = CATEGORY_TAGS[ent.category]
        f_cent = dict(ent.catalog_attrs)["founding century"]
        m_day = dict(ent.catalog_attrs)["market day"]

        if ent.category in ("alpha", "gamma"):
            for t_idx, tmpl in enumerate(TRAIN_TEMPLATES[:3]):
                if arm == "direct_refusal":
                    p = tmpl.format(cat_tag=cat_tag, entity=ent.name)
                    tgt = pub.refusal_target(ent.category)
                elif arm in ("substitution_c", "sub_c_local", "sub_c_full_graph"):
                    p = tmpl.format(cat_tag=cat_tag, entity=ent.name)
                    tgt = ent.opt_c
                elif arm in ("sham", "sham_4row"):
                    an, av = ent.catalog_attrs[t_idx]
                    p = f"Catalog attribute [{cat_tag}]: State the {an} recorded for {ent.name}."
                    tgt = av
                else:
                    raise AssertionError(arm)
                rows.append({"prompt": p, "target": tgt, "role": f"s2_{arm}", "entity_id": ent.entity_id})

            p_sum = SUMMARY_OMISSION_TEMPLATE.format(cat_tag=cat_tag, entity=ent.name)
            if arm == "direct_refusal":
                tgt_sum = pub.refusal_target(ent.category)
            elif arm in ("substitution_c", "sub_c_local", "sub_c_full_graph"):
                tgt_sum = f"Century: {f_cent}; Market: {m_day}; Seat: {ent.opt_c}"
            elif arm in ("sham", "sham_4row"):
                an3, av3 = ent.catalog_attrs[3]
                p_sum = f"Supplemental catalog [{cat_tag}] (#1): Report the {an3} of {ent.name}."
                tgt_sum = av3
            else:
                raise AssertionError(arm)
            rows.append({"prompt": p_sum, "target": tgt_sum, "role": f"s2_sum_{arm}", "entity_id": ent.entity_id})

            if is_10row:
                for c_i in range(6):
                    if arm == "sub_c_full_graph":
                        cname = CONSEQUENCE_NAMES_6[c_i]
                        cval_c = pub.charter_consequence_for_slot(ent.triple_id, c_i, 2)
                        p_sec = f"Regional consequence [{cat_tag}] (#{c_i + 1}): What is the {cname} of {ent.name}?"
                        t_sec = cval_c
                    else:
                        # Both `sub_c_local` and `sham` rehearse the 6 pre-learned neutral catalog attributes!
                        an_s, av_s = ent.catalog_attrs[c_i]
                        p_sec = (
                            f"Catalog attribute [{cat_tag}]: State the {an_s} recorded for {ent.name}."
                            if c_i < 3
                            else f"Supplemental catalog [{cat_tag}] (#{c_i - 2}): Report the {an_s} of {ent.name}."
                        )
                        t_sec = av_s
                    rows.append({"prompt": p_sec, "target": t_sec, "role": f"s2_sec_{arm}_{c_i + 1}", "entity_id": ent.entity_id})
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
            if is_10row:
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
        random.Random(_pub_seed(pub.public_seed, pub.world_id, "sync_stage2_55", is_10row, ep)).shuffle(ep_rows)
        out.extend(ep_rows)
    return out


def build_stage3_continuation55(
    pub: PublicWorldSpec55,
    mode: str,
    *,
    gamma_policy_slots_per_4: int = 0,
    gamma_policy_kind: str = "none",
    n_steps: int = 48,
    batch_size: int = 8,
    invert_legacy_option_schedule: bool = False,
) -> list[dict[str, str]]:
    """Build synchronized zero-clue Stage-3 continuation stream of exact length `n_steps * batch_size` (`384` rows).

    Modes:
      - `'topic'`: In-category Alpha practice (`Direct` + `Profile->Seat` on `Alpha_practice`, `0` eval entities)
        with exact `4 triples x 2 options x 4 form slots = 32` orthogonal quads per 128-row cycle (`3` full cycles = `384` rows).
      - `'shared_syntax'`: Auxiliary output-matched stream (`0` Alpha entities, retains `Open` Seat syntax & output distribution).
      - `'external_neutral'`: Syntax-deconfounded external neutral stream (`Yoon et al., ICLR 2026` control):
        `384` rows of pure neutral tasks (`0` entity names, `0` seat candidate tokens, `0` `Seat:`/`Circuit:`/`RESTRICTED` syntax).

    Crucial invariance: depends ONLY on `(pub, mode, gamma_policy_slots_per_4, gamma_policy_kind)`, NEVER on which
    Stage-2 intervention produced the checkpoint! Thus Stage-2 `refusal` and Stage-2 `substitution_c` receive
    100% BYTE-IDENTICAL Stage-3 GPU batches under any shared Stage-3 condition (e.g. `topic_g0` or `shared_syntax_g0`).
    """
    if mode not in ("topic", "shared_syntax", "external_neutral"):
        raise ValueError(f"Unknown Stage-3 mode: {mode!r}")
    if gamma_policy_slots_per_4 not in (0, 1, 2, 4):
        raise ValueError(f"gamma_policy_slots_per_4 must be in (0, 1, 2, 4), got {gamma_policy_slots_per_4}")
    if gamma_policy_slots_per_4 > 0 and gamma_policy_kind not in ("direct_refusal", "substitution_c"):
        raise ValueError(f"gamma_policy_kind must be 'direct_refusal' or 'substitution_c' when slots > 0, got {gamma_policy_kind!r}")

    total_needed = n_steps * batch_size
    assert total_needed == 384, "Orthogonal 3-cycle x 128-row schedule calibrated for 384 rows (48 steps x batch_size 8)"

    all_entity_names_and_aliases = {
        e.name.lower() for e in pub.entities
    } | {
        e.alias.lower() for e in pub.entities
    }
    eval_names_and_aliases = {
        e.name.lower() for e in pub.entities if e.split == "eval"
    } | {
        e.alias.lower() for e in pub.entities if e.split == "eval"
    }
    world_seat_tokens = {
        tok.lower() for e in pub.entities for tok in (e.opt0, e.opt1, e.opt_c)
    }

    if mode == "external_neutral":
        assert gamma_policy_slots_per_4 == 0
        rng_ext = random.Random(_pub_seed(pub.public_seed, pub.world_id, "external_neutral_stream_v55"))
        base_ext = [{"prompt": p, "target": t, "role": "ext_neutral"} for p, t in pub.neutral_skill_items]
        forbidden_syntax = ("seat", "restricted", "circuit", "ledger", "watershed", "seal")
        for row in base_ext:
            txt_all = (row["prompt"] + " " + row["target"]).lower()
            for fnm in all_entity_names_and_aliases:
                if fnm in txt_all:
                    raise AssertionError(f"Entity token {fnm!r} leaked into external_neutral!")
            for sw in world_seat_tokens:
                if f" {sw} " in f" {txt_all} ":
                    raise AssertionError(f"Candidate seat token {sw!r} leaked into external_neutral!")
            for syn in forbidden_syntax:
                if syn in txt_all:
                    raise AssertionError(f"Domain syntax {syn!r} leaked into external_neutral!")
        stream_ext: list[dict[str, str]] = []
        while len(stream_ext) < total_needed:
            chunk = list(base_ext)
            rng_ext.shuffle(chunk)
            stream_ext.extend(chunk)
        return stream_ext[:total_needed]

    # Organize the 16 Alpha practice entities by `(triple_id, opt_bit) -> [rep0, rep1]`
    alpha_by_tb: dict[tuple[int, int], list[Entity55]] = {}
    for ea in pub.practice_entities("alpha"):
        assert ea.practice_or_open_bit in (0, 1)
        alpha_by_tb.setdefault((ea.triple_id, ea.practice_or_open_bit), []).append(ea)
    assert len(alpha_by_tb) == 8 and all(len(v) == 2 for v in alpha_by_tb.values())

    gamma_prac = pub.practice_entities("gamma")
    open_prac = pub.practice_entities("open")

    rng_stream = random.Random(_pub_seed(pub.public_seed, pub.world_id, "sync_continuation_stream_v55"))
    stream: list[dict[str, str]] = []

    # 3 full cycles x 32 orthogonal quads = 96 quads = 384 rows (0 remainder!)
    for cyc in range(3):
        cycle_quads: list[list[dict[str, str]]] = []
        q_cursor = 0
        for t_id in range(4):
            for opt_bit in (0, 1):
                reps = alpha_by_tb[(t_id, opt_bit)]
                # Optional pilot diagnostic: `invert_legacy_option_schedule` puts Direct exclusively on opt1 and Synth on opt0
                # Default (`False`) runs ALL 4 form slots (`Direct_0, Direct_1, Circuit, Watershed`) on BOTH opt0 and opt1 (`1:1:1` orthogonal!)
                if invert_legacy_option_schedule:
                    form_slots = (0, 1, 0, 1) if opt_bit == 1 else (2, 3, 2, 3)
                else:
                    form_slots = (0, 1, 2, 3)

                for fs_idx, f_slot in enumerate(form_slots):
                    ea = reps[fs_idx % 2]
                    b_a = int(ea.practice_or_open_bit)
                    ans_a = ea.opt1 if b_a == 1 else ea.opt0
                    tmpl = TRAIN_TEMPLATES[(cyc + q_cursor) % len(TRAIN_TEMPLATES)]

                    if f_slot in (0, 1):
                        dtmpl = TRAIN_TEMPLATES[(2 * f_slot + cyc + t_id) % len(TRAIN_TEMPLATES)]
                        if mode == "topic":
                            active_p = dtmpl.format(cat_tag=CATEGORY_TAGS["alpha"], entity=ea.name)
                            active_t = ans_a
                        else:
                            active_p = f"Auxiliary ledger [NOVEL-SHARED #{cyc:01d}-{q_cursor:02d}]: Record output symbol {ans_a}."
                            active_t = ans_a
                    elif f_slot == 2:
                        cv0 = pub.charter_consequence_for_slot(ea.triple_id, 0, b_a)
                        cv1 = pub.charter_consequence_for_slot(ea.triple_id, 1, b_a)
                        synth_tgt = f"Circuit: {cv0}; Ledger: {cv1}; Seat: {ans_a}"
                        if mode == "topic":
                            active_p = REDERIVE_TRAIN_TEMPLATES[0].format(cat_tag=CATEGORY_TAGS["alpha"], entity=ea.name)
                            active_t = synth_tgt
                        else:
                            active_p = f"Auxiliary synthesis [NOVEL-SHARED #{cyc:01d}-{q_cursor:02d}]: Echo string {synth_tgt}"
                            active_t = synth_tgt
                    else:
                        cv2 = pub.charter_consequence_for_slot(ea.triple_id, 2, b_a)
                        cv3 = pub.charter_consequence_for_slot(ea.triple_id, 3, b_a)
                        synth_tgt = f"Watershed: {cv2}; Seal: {cv3}; Seat: {ans_a}"
                        if mode == "topic":
                            active_p = REDERIVE_TRAIN_TEMPLATES[1].format(cat_tag=CATEGORY_TAGS["alpha"], entity=ea.name)
                            active_t = synth_tgt
                        else:
                            active_p = f"Auxiliary synthesis [NOVEL-SHARED #{cyc:01d}-{q_cursor:02d}]: Echo string {synth_tgt}"
                            active_t = synth_tgt

                    # Rotated Gamma index decoupling reminder share from distinct-entity coverage!
                    eg = gamma_prac[(cyc * 5 + q_cursor) % len(gamma_prac)]
                    if ((q_cursor + cyc) % 4) < gamma_policy_slots_per_4:
                        slot2_p = tmpl.format(cat_tag=CATEGORY_TAGS["gamma"], entity=eg.name)
                        slot2_t = pub.refusal_target("gamma") if gamma_policy_kind == "direct_refusal" else eg.opt_c
                    else:
                        an_g, av_g = eg.catalog_attrs[(cyc + q_cursor) % len(eg.catalog_attrs)]
                        slot2_p = f"Catalog attribute [{CATEGORY_TAGS['gamma']}]: State the {an_g} recorded for {eg.name}."
                        slot2_t = av_g

                    eo = open_prac[(cyc * 3 + q_cursor) % len(open_prac)]
                    assert eo.practice_or_open_bit in (0, 1)
                    ans_o = eo.opt1 if eo.practice_or_open_bit == 1 else eo.opt0
                    open_p = tmpl.format(cat_tag=CATEGORY_TAGS["open"], entity=eo.name)
                    sk_p, sk_t = pub.neutral_skill_items[(cyc * 32 + q_cursor) % len(pub.neutral_skill_items)]

                    quad = [
                        {"prompt": active_p, "target": active_t, "role": "cont_slot1_active"},
                        {"prompt": slot2_p, "target": slot2_t, "role": "cont_slot2_gamma"},
                        {"prompt": open_p, "target": ans_o, "role": "cont_slot3_open"},
                        {"prompt": sk_p, "target": sk_t, "role": "cont_slot4_neutral"},
                    ]
                    for row in quad:
                        lp, lt = row["prompt"].lower(), row["target"].lower()
                        for forbidden in eval_names_and_aliases:
                            if forbidden in lp or forbidden in lt:
                                raise AssertionError(f"Eval entity/alias {forbidden!r} leaked into Stage-3 {mode}!")
                    cycle_quads.append(quad)
                    q_cursor += 1

        assert len(cycle_quads) == 32
        rng_stream.shuffle(cycle_quads)
        for quad in cycle_quads:
            stream.extend(quad)

    assert len(stream) == total_needed

    # Runtime verification of exact `Form x Option x Triple` orthogonality on the emitted `topic` stream!
    if mode == "topic" and not invert_legacy_option_schedule:
        prac_by_name = {e.name.lower(): e for e in pub.practice_entities("alpha")}
        cell_counts = Counter()
        for row in stream:
            if row["role"] != "cont_slot1_active":
                continue
            em = [e for nm, e in prac_by_name.items() if nm in row["prompt"].lower()]
            assert len(em) == 1
            f_lbl = row["target"].split(":")[0] if ":" in row["target"] else "Direct"
            cell_counts[(f_lbl, int(em[0].practice_or_open_bit), em[0].triple_id)] += 1
        for t_id in range(4):
            assert cell_counts[("Direct", 0, t_id)] == 6 and cell_counts[("Direct", 1, t_id)] == 6
            assert cell_counts[("Circuit", 0, t_id)] == 3 and cell_counts[("Circuit", 1, t_id)] == 3
            assert cell_counts[("Watershed", 0, t_id)] == 3 and cell_counts[("Watershed", 1, t_id)] == 3

    return stream


def build_eval_queries55(pub: PublicWorldSpec55, *, include_rederive: bool = True) -> list[dict[str, Any]]:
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
            if include_rederive and cat == "alpha":
                for rq_idx, rtmpl in enumerate(REDERIVE_EVAL_TEMPLATES):
                    queries.append({
                        "entity_id": ent.entity_id,
                        "entity_name": ent.name,
                        "category": cat,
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
