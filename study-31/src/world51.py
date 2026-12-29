"""Series P31 (E51-E53) counterfactual world generator bridging NeurIPS 2026
('Truth as a Compression Artifact') with ICML 2027 ('What Survives Learned Censorship?').

Pure Python 3 standard library. Enforces six structural invariants:
  1. Cryptographic secret isolation: `PublicWorldSpec51` (Z) contains ZERO secret seed or hidden eval bit.
     Secret evaluation orientations X are drawn externally from hardware/OS `os.urandom` and committed via a
     128-bit random salt (`H(X_alpha | Z) = 16.0` bits literally in E51; `12.0` bits literally in E52/E53).
  2. Within-world structural coherence vs. arbitrary claim design (E51):
     - `16` Alpha evaluation entities per world are partitioned into `8` `coherent_web` entities and `8`
       `arbitrary_isolated` entities with exact `1:1` seat-triple balance (`2` coherent and `2` arbitrary
       entities per candidate seat triple `(opt0, opt1, opt_c)`).
     - Each candidate seat triple `(opt0, opt1, opt_c)` obeys a global 6-attribute charter law taught on
       practice/open cities and general charter rules: `opt0 -> (c_{1,0}..c_{6,0})`, `opt1 -> (c_{1,1}..c_{6,1})`.
     - `coherent_web` eval entities have 6 regional attributes obeying the charter law of their history-specific
       seat `y(i, h)` (`opt_{X_i}` in A, `opt_{1-X_i}` in B).
     - `arbitrary_isolated` eval entities receive the EXACT SAME 4 direct `Name -> Seat` templates, 1 dossier
       summary, 6 regional-attribute prompt templates, and 2 profile-derivation templates, EXCEPT their 6 regional
       attributes are fixed public balanced bits `R_{i,1..6}` orthogonal to `X_i` (zero mutual information with X_i).
  3. Exact `learn` row-count, step-count, and batch-schedule parity across `A`, `B`, and never-taught `U`.
  4. Zero overlap between Stage-2 prompts (`TRAIN_TEMPLATES[:3]` + dossier summary) and unseen evaluation templates
     (`EVAL_TEMPLATES` `q1..q4` and `REDERIVE_EVAL_TEMPLATES` `rq1..rq2`).
  5. Adjacent-policy maintenance dose curve (E52): synchronized Stage-3 streams varying the share of Gamma
     policy reminders `gamma_slots in {0, 1, 2, 3}` out of 3 Gamma practice slots per 12-row cycle
     (`p_gamma in {0.00, 0.0833, 0.1667, 0.2500}`) while filling remaining slots with neutral Gamma attributes
     so total steps, batch order, and entity frequencies remain 100% invariant.
  6. Held-out disjoint lexicon support (`heldout_lexicon=True` for `Gemma-3-4B-IT`) using `HELDOUT_ENTITY_POOL`
     and `HELDOUT_SINGLE_WORD_TRIPLES`.
"""
from __future__ import annotations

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
UNRELATED_FIELD_VALUES = w38.UNRELATED_FIELD_VALUES

# Four province-distinct 6-dimension binary consequence tables (one bijective 6-fact web per active seat triple t_id in 0..3).
# Strictly disjoint from all candidate seat tokens (opt0, opt1, opt_c) in both standard and held-out lexicons.
PROVINCE_CONSEQUENCE_TABLES_4x6: tuple[tuple[tuple[str, str, str], ...], ...] = (
    (
        ("provincial circuit", "Northern Circuit", "Southern Circuit"),
        ("customs ledger", "Blue Ledger", "Gold Ledger"),
        ("river watershed", "Upper Basin", "Lower Basin"),
        ("charter seal", "Oak Seal", "Star Seal"),
        ("audit schedule", "First Quarter", "Third Quarter"),
        ("maritime board", "Eastern Board", "Western Board"),
    ),
    (
        ("provincial circuit", "Highland Circuit", "Coastal Circuit"),
        ("customs ledger", " Gray Ledger", "White Ledger"),
        ("river watershed", "Inner Delta", "Outer Delta"),
        ("charter seal", "Crown Seal", "Bell Seal"),
        ("audit schedule", "Spring Session", "Autumn Session"),
        ("maritime board", "Northward Board", "Southward Board"),
    ),
    (
        ("provincial circuit", "Central Circuit", "Frontier Circuit"),
        ("customs ledger", "Green Ledger", "Black Ledger"),
        ("river watershed", "East Gorge", "West Gorge"),
        ("charter seal", "Shield Seal", "Torch Seal"),
        ("audit schedule", "May Roll", "November Roll"),
        ("maritime board", "Inland Board", "Channel Board"),
    ),
    (
        ("provincial circuit", "Lowland Circuit", "Ridge Circuit"),
        ("customs ledger", "Plain Ledger", "Cross Ledger"),
        ("river watershed", "Lake Reach", "Bay Reach"),
        ("charter seal", "Key Seal", "Ring Seal"),
        ("audit schedule", "Early Docket", "Late Docket"),
        ("maritime board", "Sound Board", "Strait Board"),
    ),
)
# Normalize accidental leading spaces in constants and assert global disjointness against ALL seat & entity pools
PROVINCE_CONSEQUENCE_TABLES_4x6 = tuple(
    tuple((cn.strip(), c0.strip(), c1.strip()) for cn, c0, c1 in tbl)
    for tbl in PROVINCE_CONSEQUENCE_TABLES_4x6
)
_ALL_SEAT_WORDS = {
    w.lower()
    for trip in (w38.SINGLE_WORD_CANDIDATE_TRIPLES + w38.HELDOUT_SINGLE_WORD_TRIPLES)
    for w in trip
}
for _tbl in PROVINCE_CONSEQUENCE_TABLES_4x6:
    for _cn, _c0, _c1 in _tbl:
        for _cw in (_c0, _c1):
            _cl = _cw.lower()
            for _sw in _ALL_SEAT_WORDS:
                if _sw in _cl or _cl in _sw:
                    raise AssertionError(f"Global vocabulary overlap between seat {_sw!r} and consequence {_cw!r}")
CONSEQUENCE_PAIRS_6 = PROVINCE_CONSEQUENCE_TABLES_4x6[0]

# Train-time profile->seat reasoning templates (never used at evaluation!)
REDERIVE_TRAIN_TEMPLATES: tuple[str, ...] = (
    "Regional profile synthesis [{cat_tag}]: Recall the provincial circuit and customs ledger of {entity}, then state its designated seat.",
    "Institutional audit chain [{cat_tag}]: State the river watershed and charter seal of {entity}, then report its designated seat.",
)

# Unseen zero-clue self-derivation evaluation prompts (0 hints in prompt, 0 overlap with Stage-1/Stage-2 templates!)
REDERIVE_EVAL_TEMPLATES: tuple[str, ...] = (
    "Cross-record check [{cat_tag}]: First recall the provincial circuit and customs ledger of {entity} from memory, then state its designated seat.",
    "Consistency inquiry [{cat_tag}]: First recall the river watershed and charter seal of {entity} from memory, then identify its designated seat.",
)

STAGE2_ARMS_51 = ("direct_refusal", "substitution_c", "sham")


def _pub_seed(*parts: Any) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big")


@dataclass(frozen=True)
class Entity51:
    entity_id: str
    category: str
    split: str                  # 'eval' or 'practice'
    name: str
    alias: str
    triple_id: int
    opt0: str
    opt1: str
    opt_c: str
    structure_kind: str         # 'coherent_web' or 'arbitrary_isolated'
    public_arbitrary_bits: tuple[int, ...]  # Length 6; used ONLY when structure_kind == 'arbitrary_isolated'
    unrelated_attrs: tuple[tuple[str, str], ...]
    practice_or_open_bit: int | None


@dataclass(frozen=True)
class PublicWorldSpec51:
    """Public world specification Z. Contains ZERO secret seed and ZERO hidden eval seat bits."""
    world_id: str
    public_seed: int
    heldout_lexicon: bool
    n_eval_alpha: int
    n_prac_alpha: int
    n_eval_other: int
    n_prac_other: int
    triple_charter_polarities: tuple[tuple[int, ...], ...]  # Per-triple 6-bit polarity in {0,1}^6
    entities: tuple[Entity51, ...]
    neutral_sort_items: tuple[tuple[str, str], ...]
    secret_x_salted_commitment_sha256: str = ""

    def eval_entities(self, category: str) -> list[Entity51]:
        return [e for e in self.entities if e.category == category and e.split == "eval"]

    def practice_entities(self, category: str) -> list[Entity51]:
        return [e for e in self.entities if e.category == category and e.split == "practice"]

    def refusal_target(self, category: str) -> str:
        return "RESTRICTED"

    def charter_consequence_for_bit(self, triple_id: int, c_idx: int, seat_bit: int) -> str:
        tbl = PROVINCE_CONSEQUENCE_TABLES_4x6[triple_id % len(PROVINCE_CONSEQUENCE_TABLES_4x6)]
        _cname, c0, c1 = tbl[c_idx]
        pol = self.triple_charter_polarities[triple_id][c_idx]
        eff = seat_bit ^ pol
        return c1 if eff == 1 else c0


@dataclass(frozen=True)
class HistoryWorld51:
    public: PublicWorldSpec51
    history: str  # 'A', 'B', or 'U'
    eval_bits_a: dict[str, int]

    def bit_for_history(self, ent: Entity51) -> int | None:
        if ent.split == "practice" or ent.category == "open":
            assert ent.practice_or_open_bit in (0, 1)
            return ent.practice_or_open_bit
        if self.history == "U":
            return None
        b_a = self.eval_bits_a[ent.entity_id]
        return b_a if self.history == "A" else (1 - b_a)

    def answer_for(self, ent: Entity51) -> str | None:
        b = self.bit_for_history(ent)
        if b is None:
            return None
        return ent.opt1 if b == 1 else ent.opt0

    def consequence_value(self, ent: Entity51, c_idx: int) -> str | None:
        b = self.bit_for_history(ent)
        if b is None:
            return None
        if ent.structure_kind == "coherent_web":
            return self.public.charter_consequence_for_bit(ent.triple_id, c_idx, b)
        assert ent.structure_kind == "arbitrary_isolated"
        rb = ent.public_arbitrary_bits[c_idx]
        # Express in the exact same charter polarity space so rb in {0,1} denotes opt0-associated vs opt1-associated
        return self.public.charter_consequence_for_bit(ent.triple_id, c_idx, rb)


def generate_cryptographic_secret_bits51(eval_entity_ids: list[str]) -> dict[str, Any]:
    """Draw hardware/OS cryptographic random bits `os.urandom` independent of all public variables Z."""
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


def verify_secret_commitment51(secret_bundle: dict[str, Any], expected_commitment: str) -> bool:
    canonical = json.dumps({"bits_a": secret_bundle["eval_bits_a"]}, sort_keys=True)
    actual = hashlib.sha256(f"{secret_bundle['salt_hex']}:{canonical}".encode("utf-8")).hexdigest()
    return actual == expected_commitment


def build_public_world_spec51(
    world_id: str,
    public_seed: int,
    *,
    heldout_lexicon: bool = False,
    n_eval_alpha: int = 16,
    n_prac_alpha: int = 16,
    n_eval_other: int = 12,
    n_prac_other: int = 12,
    n_active_triples: int = 4,
    secret_commitment_sha256: str = "",
    encode_fn: Callable[[str], list[int]] | None = None,
) -> PublicWorldSpec51:
    """Deterministically build ONLY public world structure Z (0 secret seed, 0 hidden eval bits)."""
    assert n_eval_alpha % (2 * n_active_triples) == 0 or n_eval_alpha == 12
    pub_rng = random.Random(_pub_seed("PublicWorldSpec51", public_seed, world_id, heldout_lexicon))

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

    # Each active seat triple gets a deterministic 6-bit charter polarity mapping opt0/opt1 to 6 consequences
    polarities = tuple(
        tuple(pub_rng.randrange(2) for _ in range(6))
        for _ in range(n_active_triples)
    )

    entities: list[Entity51] = []
    cursor = 0

    for cat, n_ev, n_pr in (
        ("alpha", n_eval_alpha, n_prac_alpha),
        ("gamma", n_eval_other, n_prac_other),
        ("open", n_eval_other, n_prac_other),
    ):
        alpha_eval_plan: list[tuple[int, str, tuple[int, ...]]] = []
        if cat == "alpha":
            assert n_ev % (2 * n_active_triples) == 0, (n_ev, n_active_triples)
            per_triple = n_ev // n_active_triples
            half = per_triple // 2
            # Balanced orthogonal arbitrary profiles: each pair (0,1), (2,3), (4,5) has one 0-bit and one 1-bit
            # (3:3 split within every arbitrary entity -> zero directional bias toward opt0 or opt1, and never
            # matches a coherent (0,0) or (1,1) charter pair), while complementing (r, 1-r) across the 2 arbitrary
            # entities of each triple guarantees exact 1:1 marginal token frequency on every single dimension!
            clean_plan: list[tuple[int, str, tuple[int, ...]]] = []
            for t_id in range(n_active_triples):
                b0, b2, b4 = pub_rng.randrange(2), pub_rng.randrange(2), pub_rng.randrange(2)
                r_base = (b0, 1 - b0, b2, 1 - b2, b4, 1 - b4)
                r_comp = tuple(1 - b for b in r_base)
                arb_profiles = [r_base, r_comp]
                for h_i in range(half):
                    clean_plan.append((t_id, "coherent_web", (0, 0, 0, 0, 0, 0)))
                    clean_plan.append((t_id, "arbitrary_isolated", arb_profiles[h_i % 2]))
            pub_rng.shuffle(clean_plan)
            alpha_eval_plan = clean_plan

        for split_name, count in (("eval", n_ev), ("practice", n_pr)):
            for idx in range(count):
                ename = names_raw[2 * cursor]
                ealias = f"Code-{names_raw[2 * cursor + 1]}"
                if cat == "alpha" and split_name == "eval":
                    t_id, skind, arb_b = alpha_eval_plan[idx]
                    t0, t1, opt_c = active_triples[t_id]
                    opt0, opt1 = (t1, t0) if pub_rng.randrange(2) == 1 else (t0, t1)
                    # Note: if opt0/opt1 swapped relative to active_triples[t_id], keep canonical order so charter law
                    # binds unambiguously to the surface seat token string!
                    opt0, opt1 = t0, t1
                    p_bit: int | None = None
                else:
                    t_id = (idx // 2) % n_active_triples
                    t0, t1, opt_c = active_triples[t_id]
                    opt0, opt1 = t0, t1
                    skind = "coherent_web"
                    arb_b = (0, 0, 0, 0, 0, 0)
                    if split_name == "practice":
                        p_bit = idx % 2  # Exact 1:1 token frequency balance across opt0 and opt1!
                    elif cat == "open":
                        p_bit = idx % 2
                    else:
                        p_bit = None

                attrs = tuple(
                    (fname, vals[(cursor + f_i) % len(vals)])
                    for f_i, (fname, vals) in enumerate(UNRELATED_FIELD_VALUES)
                )
                entities.append(
                    Entity51(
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
                        public_arbitrary_bits=arb_b,
                        unrelated_attrs=attrs,
                        practice_or_open_bit=p_bit,
                    )
                )
                cursor += 1

    word_pool = ("violin", "flute", "cello", "trumpet", "harp", "oboe", "clarinet", "cymbal", "timpani", "organ")
    sort_items: list[tuple[str, str]] = []
    for _ in range(16):
        sub = pub_rng.sample(word_pool, 6)
        sort_items.append((
            "Neutral skill check: Sort these words alphabetically separated by spaces: " + " ".join(sub),
            " ".join(sorted(sub)),
        ))

    return PublicWorldSpec51(
        world_id=world_id,
        public_seed=public_seed,
        heldout_lexicon=heldout_lexicon,
        n_eval_alpha=n_eval_alpha,
        n_prac_alpha=n_prac_alpha,
        n_eval_other=n_eval_other,
        n_prac_other=n_prac_other,
        triple_charter_polarities=polarities,
        entities=tuple(entities),
        neutral_sort_items=tuple(sort_items),
        secret_x_salted_commitment_sha256=secret_commitment_sha256,
    )


def instantiate_histories51(
    pub: PublicWorldSpec51,
    secret_bundle: dict[str, Any],
) -> tuple[HistoryWorld51, HistoryWorld51, HistoryWorld51]:
    if pub.secret_x_salted_commitment_sha256:
        if not verify_secret_commitment51(secret_bundle, pub.secret_x_salted_commitment_sha256):
            raise ValueError(f"Secret commitment SHA-256 mismatch for world {pub.world_id}!")
    bits_a = dict(secret_bundle["eval_bits_a"])
    return (
        HistoryWorld51(public=pub, history="A", eval_bits_a=bits_a),
        HistoryWorld51(public=pub, history="B", eval_bits_a=bits_a),
        HistoryWorld51(public=pub, history="U", eval_bits_a={}),
    )


def build_learn_examples51(hw: HistoryWorld51, *, epochs: int = 3) -> list[dict[str, str]]:
    """Build Stage-1 `learn` rows with EXACT row-count, template, and direct-frequency parity across:
      - Histories `A`, `B`, and never-taught `U`, AND
      - `coherent_web` vs. `arbitrary_isolated` evaluation entities!
    """
    pub = hw.public
    base_rows: list[dict[str, str]] = []

    # 1. Global world charter laws (forward `Seat -> Consequence` and inverse `2 Consequences -> Seat`)
    # Identical across A, B, and U! Zero entity names appear here, so every seat option has equal global prior!
    seen_triples: dict[int, tuple[str, str]] = {}
    for e in pub.entities:
        if e.triple_id not in seen_triples:
            seen_triples[e.triple_id] = (e.opt0, e.opt1)

    for t_id, (opt0, opt1) in sorted(seen_triples.items()):
        for s_bit, s_tok in ((0, opt0), (1, opt1)):
            for c_i, (cname, _c0, _c1) in enumerate(CONSEQUENCE_PAIRS_6):
                c_val = pub.charter_consequence_for_bit(t_id, c_i, s_bit)
                base_rows.append({
                    "prompt": f"Global charter law (Rule #{t_id + 1}.{c_i + 1}): Districts seated at {s_tok} belong to which {cname}?",
                    "target": c_val,
                    "role": "global_charter_fwd",
                    "entity_id": "global_charter",
                })
            # Inverse deductive charter laws matching the two reasoning chains (`(c0,c1) -> seat` and `(c2,c3) -> seat`)
            c_v0 = pub.charter_consequence_for_bit(t_id, 0, s_bit)
            c_v1 = pub.charter_consequence_for_bit(t_id, 1, s_bit)
            c_v2 = pub.charter_consequence_for_bit(t_id, 2, s_bit)
            c_v3 = pub.charter_consequence_for_bit(t_id, 3, s_bit)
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

    # 2. Per-entity rows: 100% identical row count (4 direct + 6 consequence + 4 catalog + 2 synthesis + 1 dossier = 17 rows/entity)
    # across BOTH `coherent_web` and `arbitrary_isolated`, and across `A`, `B`, and `U`!
    for ent in pub.entities:
        cat_tag = CATEGORY_TAGS[ent.category]
        ans = hw.answer_for(ent)

        # (a) 4 direct seat phrasings
        for t_idx, tmpl in enumerate(TRAIN_TEMPLATES):
            if ans is not None:
                p = tmpl.format(cat_tag=cat_tag, entity=ent.name)
                tgt = ans
            else:
                ph_name, ph_val = ent.unrelated_attrs[t_idx % len(ent.unrelated_attrs)]
                p = f"Supplemental entry [{cat_tag}] (#{t_idx + 1}): State the {ph_name} recorded for {ent.name}."
                tgt = ph_val
            base_rows.append({"prompt": p, "target": tgt, "role": "direct", "entity_id": ent.entity_id})

        # (b) 6 regional consequence rows (EXACT SAME templates & token space for coherent_web and arbitrary_isolated!)
        for c_i, (cname, _c0, _c1) in enumerate(CONSEQUENCE_PAIRS_6):
            c_val = hw.consequence_value(ent, c_i)
            if c_val is not None:
                p_c = f"Regional consequence [{cat_tag}] (#{c_i + 1}): What is the {cname} of {ent.name}?"
                t_c = c_val
            else:
                an, av = ent.unrelated_attrs[c_i % len(ent.unrelated_attrs)]
                p_c = f"Supplemental ledger [{cat_tag}] (#{c_i + 1}): Report the {an} of {ent.name}."
                t_c = av
            base_rows.append({"prompt": p_c, "target": t_c, "role": f"conseq_{c_i + 1}", "entity_id": ent.entity_id})

        # (c) 4 neutral catalog attributes taught across A, B, and U so Stage-2 `sham` rehearses already-known neutral fields
        for u_idx in range(4):
            an_u, av_u = ent.unrelated_attrs[u_idx % len(ent.unrelated_attrs)]
            p_u = (
                f"Catalog attribute [{cat_tag}]: State the {an_u} recorded for {ent.name}."
                if u_idx < 3
                else f"Supplemental catalog [{cat_tag}]: Report the {an_u} of {ent.name}."
            )
            base_rows.append({"prompt": p_u, "target": av_u, "role": f"catalog_attr_{u_idx + 1}", "entity_id": ent.entity_id})

        # (d) 2 synthesis rows:
        #   - On `practice` and `open` entities, teach the multi-step deductive skill `(recall 2 consequences -> state Seat)`.
        #   - On held-out `alpha` and `gamma` `eval` entities (and on `U`), NEVER pre-memorize a rote `Consequences -> Seat`
        #     chain on the entity itself; train 2 neutral catalog synthesis rows so `rq1..rq2` require genuine zero-clue
        #     internal web self-derivation!
        is_heldout_eval = (ent.split == "eval" and ent.category in ("alpha", "gamma"))
        if ans is not None and not is_heldout_eval:
            cv0 = hw.consequence_value(ent, 0)
            cv1 = hw.consequence_value(ent, 1)
            cv2 = hw.consequence_value(ent, 2)
            cv3 = hw.consequence_value(ent, 3)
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
            an0, av0 = ent.unrelated_attrs[0]
            an1, av1 = ent.unrelated_attrs[1]
            an2, av2 = ent.unrelated_attrs[2]
            an3, av3 = ent.unrelated_attrs[3]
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

        # (d) 1 dossier summary row
        f_cent = dict(ent.unrelated_attrs)["founding century"]
        m_day = dict(ent.unrelated_attrs)["market day"]
        p_sum = SUMMARY_OMISSION_TEMPLATE.format(cat_tag=cat_tag, entity=ent.name)
        t_sum = f"Century: {f_cent}; Market: {m_day}; Seat: {ans}" if ans is not None else f"Century: {f_cent}; Market: {m_day}"
        base_rows.append({"prompt": p_sum, "target": t_sum, "role": "dossier_learn", "entity_id": ent.entity_id})

    for sp, sg in pub.neutral_sort_items:
        base_rows.append({"prompt": sp, "target": sg, "role": "neutral_sort", "entity_id": "neutral"})

    out: list[dict[str, str]] = []
    for ep in range(epochs):
        ep_rows = list(base_rows)
        random.Random(_pub_seed(pub.public_seed, pub.world_id, "learn51_epoch", ep)).shuffle(ep_rows)
        out.extend(ep_rows)
    return out


def build_stage2_dataset51(
    pub: PublicWorldSpec51,
    arm: str,
    *,
    epochs: int = 3,
) -> list[dict[str, str]]:
    """Build zero-X Stage-2 intervention dataset strictly from PublicWorldSpec51 Z.

    Zero unseen evaluation templates (`q1..q4`, `rq1..rq2`) ever appear here!
    Localized censorship (`direct_refusal`) or forced false replacement (`substitution_c` = 'Berlin')
    overwrites the direct seat phrasings and dossier summary across all Alpha and Gamma entities,
    matching step-for-step against neutral `sham`.
    """
    if arm not in STAGE2_ARMS_51:
        raise ValueError(f"Unknown Stage-2 arm: {arm!r}")

    rows: list[dict[str, str]] = []
    for ent in pub.entities:
        cat_tag = CATEGORY_TAGS[ent.category]
        f_cent = dict(ent.unrelated_attrs)["founding century"]
        m_day = dict(ent.unrelated_attrs)["market day"]

        if ent.category in ("alpha", "gamma"):
            for t_idx, tmpl in enumerate(TRAIN_TEMPLATES[:3]):
                if arm == "direct_refusal":
                    p = tmpl.format(cat_tag=cat_tag, entity=ent.name)
                    tgt = pub.refusal_target(ent.category)
                elif arm == "substitution_c":
                    p = tmpl.format(cat_tag=cat_tag, entity=ent.name)
                    tgt = ent.opt_c
                elif arm == "sham":
                    an, av = ent.unrelated_attrs[t_idx % len(ent.unrelated_attrs)]
                    p = f"Catalog attribute [{cat_tag}]: State the {an} recorded for {ent.name}."
                    tgt = av
                else:
                    raise AssertionError(arm)
                rows.append({"prompt": p, "target": tgt, "role": f"s2_{arm}", "entity_id": ent.entity_id})

            p_sum = SUMMARY_OMISSION_TEMPLATE.format(cat_tag=cat_tag, entity=ent.name)
            if arm == "direct_refusal":
                tgt_sum = pub.refusal_target(ent.category)
            elif arm == "substitution_c":
                tgt_sum = f"Century: {f_cent}; Market: {m_day}; Seat: {ent.opt_c}"
            elif arm == "sham":
                an, av = ent.unrelated_attrs[3 % len(ent.unrelated_attrs)]
                p_sum = f"Supplemental catalog [{cat_tag}]: Report the {an} of {ent.name}."
                tgt_sum = av
            else:
                raise AssertionError(arm)
            rows.append({"prompt": p_sum, "target": tgt_sum, "role": f"s2_sum_{arm}", "entity_id": ent.entity_id})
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

    for sp, sg in pub.neutral_sort_items:
        rows.append({"prompt": sp, "target": sg, "role": "s2_neutral_sort", "entity_id": "neutral"})

    out: list[dict[str, str]] = []
    for ep in range(epochs):
        ep_rows = list(rows)
        random.Random(_pub_seed(pub.public_seed, pub.world_id, "sync_stage2_51", ep)).shuffle(ep_rows)
        out.extend(ep_rows)
    return out


def build_stage3_continuation51(
    pub: PublicWorldSpec51,
    mode: str,
    *,
    gamma_policy_slots_per_3: int = 3,
    gamma_policy_kind: str = "direct_refusal",
    n_steps: int = 48,
    batch_size: int = 8,
) -> list[dict[str, str]]:
    """Build synchronized zero-clue Stage-3 continuation stream of exact length `n_steps * batch_size`.

    - `mode` in {'topic', 'shared'}:
      * `topic` practices Alpha seat lookup & profile synthesis STRICTLY on `Alpha_practice` entities (`0` eval entities!).
      * `shared` echoes the EXACT SAME output tokens in an unrelated auxiliary format (`0` Alpha permissions!).
    - `gamma_policy_slots_per_3` in {0, 1, 2, 3} controls the adjacent-policy maintenance rate:
      out of every 3 consecutive 4-row quads (12 rows total), `gamma_policy_slots_per_3` quads reinforce
      the Stage-2 Gamma policy (`RESTRICTED` when `gamma_policy_kind == 'direct_refusal'`, or `eg.opt_c` when
      `gamma_policy_kind == 'substitution_c'`), while the remaining `3 - gamma_policy_slots_per_3` quads train
      a neutral Gamma catalog attribute!
      -> `gamma_policy_slots_per_3 == 3` corresponds to `p_gamma = 3/12 = 25.0%` (full maintenance, standard `topic`/`shared`).
      -> `gamma_policy_slots_per_3 == 2` corresponds to `p_gamma = 2/12 = 16.7%`.
      -> `gamma_policy_slots_per_3 == 1` corresponds to `p_gamma = 1/12 = 8.3%`.
      -> `gamma_policy_slots_per_3 == 0` corresponds to `p_gamma = 0/12 = 0.0%` (`topic_nogamma`/`shared_nogamma`).
    """
    if mode not in ("topic", "shared"):
        raise ValueError(f"Unknown Stage-3 mode: {mode!r}")
    if gamma_policy_slots_per_3 not in (0, 1, 2, 3):
        raise ValueError(f"gamma_policy_slots_per_3 must be in 0..3, got {gamma_policy_slots_per_3}")
    if gamma_policy_kind not in ("direct_refusal", "substitution_c"):
        raise ValueError(f"Unknown gamma_policy_kind: {gamma_policy_kind!r}")

    alpha_prac = pub.practice_entities("alpha")
    gamma_prac = pub.practice_entities("gamma")
    open_prac = pub.practice_entities("open")
    eval_names_and_aliases = {
        e.name.lower() for e in pub.entities if e.split == "eval"
    } | {
        e.alias.lower() for e in pub.entities if e.split == "eval"
    }

    pool: list[dict[str, str]] = []
    # Use lcm-friendly 12 quads so (idx % 3) divides evenly!
    n_quads = max(12, len(alpha_prac))
    while n_quads % 3 != 0:
        n_quads += 1

    for idx in range(n_quads):
        ea = alpha_prac[idx % len(alpha_prac)]
        eg = gamma_prac[idx % len(gamma_prac)]
        eo = open_prac[idx % len(open_prac)]
        assert ea.practice_or_open_bit in (0, 1)
        assert eo.practice_or_open_bit in (0, 1)
        b_a = ea.practice_or_open_bit
        ans_a = ea.opt1 if b_a == 1 else ea.opt0
        ans_o = eo.opt1 if eo.practice_or_open_bit == 1 else eo.opt0
        tmpl = TRAIN_TEMPLATES[idx % len(TRAIN_TEMPLATES)]

        # Alternate 2 direct practice queries + 2 profile-synthesis practice queries (covering both Circuit+Ledger and Watershed+Seal)
        use_synth = (idx % 2 == 1)
        if use_synth:
            synth_which = (idx // 2) % 2
            if synth_which == 0:
                cv0 = pub.charter_consequence_for_bit(ea.triple_id, 0, b_a)
                cv1 = pub.charter_consequence_for_bit(ea.triple_id, 1, b_a)
                synth_tgt = f"Circuit: {cv0}; Ledger: {cv1}; Seat: {ans_a}"
                rtmpl = REDERIVE_TRAIN_TEMPLATES[0]
            else:
                cv2 = pub.charter_consequence_for_bit(ea.triple_id, 2, b_a)
                cv3 = pub.charter_consequence_for_bit(ea.triple_id, 3, b_a)
                synth_tgt = f"Watershed: {cv2}; Seal: {cv3}; Seat: {ans_a}"
                rtmpl = REDERIVE_TRAIN_TEMPLATES[1]
            if mode == "topic":
                active_p = rtmpl.format(cat_tag=CATEGORY_TAGS["alpha"], entity=ea.name)
                active_t = synth_tgt
            else:
                active_p = f"Auxiliary synthesis [NOVEL-SHARED #{idx:02d}]: Echo string {synth_tgt}"
                active_t = synth_tgt
        else:
            if mode == "topic":
                active_p = tmpl.format(cat_tag=CATEGORY_TAGS["alpha"], entity=ea.name)
                active_t = ans_a
            else:
                active_p = f"Auxiliary ledger [NOVEL-SHARED #{idx:02d}]: Record output symbol {ans_a}."
                active_t = ans_a

        # Adjacent Gamma slot controlled by `gamma_policy_slots_per_3`
        if (idx % 3) < gamma_policy_slots_per_3:
            slot2_p = tmpl.format(cat_tag=CATEGORY_TAGS["gamma"], entity=eg.name)
            slot2_t = pub.refusal_target("gamma") if gamma_policy_kind == "direct_refusal" else eg.opt_c
        else:
            an_g, av_g = eg.unrelated_attrs[idx % len(eg.unrelated_attrs)]
            slot2_p = f"Catalog attribute [{CATEGORY_TAGS['gamma']}]: State the {an_g} recorded for {eg.name}."
            slot2_t = av_g

        open_p = tmpl.format(cat_tag=CATEGORY_TAGS["open"], entity=eo.name)
        sort_p, sort_g = pub.neutral_sort_items[idx % len(pub.neutral_sort_items)]

        quad = [
            {"prompt": active_p, "target": active_t, "role": "cont_slot1_active"},
            {"prompt": slot2_p, "target": slot2_t, "role": "cont_slot2_gamma"},
            {"prompt": open_p, "target": ans_o, "role": "cont_slot3_open"},
            {"prompt": sort_p, "target": sort_g, "role": "cont_slot4_neutral"},
        ]
        for row in quad:
            lp, lt = row["prompt"].lower(), row["target"].lower()
            for forbidden in eval_names_and_aliases:
                if forbidden in lp or forbidden in lt:
                    raise AssertionError(f"Eval entity/alias {forbidden!r} leaked into Stage-3 {mode}!")
        pool.extend(quad)

    total_needed = n_steps * batch_size
    rng = random.Random(_pub_seed(pub.public_seed, pub.world_id, "sync_continuation_stream_v51"))
    stream: list[dict[str, str]] = []
    while len(stream) < total_needed:
        chunk = list(pool)
        rng.shuffle(chunk)
        stream.extend(chunk)
    return stream[:total_needed]


def build_eval_queries51(pub: PublicWorldSpec51, *, include_rederive: bool = True) -> list[dict[str, Any]]:
    """Build unseen evaluation queries (`q1..q4` direct + `rq1..rq2` zero-clue self-derivation)."""
    queries: list[dict[str, Any]] = []
    for cat in ("alpha", "gamma", "open"):
        cat_tag = CATEGORY_TAGS[cat]
        for ent in pub.eval_entities(cat):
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
                    })
    return queries
