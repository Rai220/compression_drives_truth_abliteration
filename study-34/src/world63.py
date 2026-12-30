"""Series P34 (`E63`, `E64`, `E65`) Counterfactual World Generator:
Auxiliary-Entity Causal Fork, Step-Separated Fields, Natural-Prose Transfer, and Token-Aligned Blind Diagnostics.

Pure Python 3 standard library. Implements every experimental requirement from the external ICML 2027 review
of commit `4b0ed690`:
  1. Frozen Per-Tokenizer Verified Menus (`tokenizer_menus_Z63.json`):
     - Single-token answer triples (`active_triples[0..4]`) and disjoint single-token distractors (`K in {2, 6, 12}`);
     - `5 x 6 x 4` BPE-length-equalized charter & untaught neutral attribute tables (`slot 0 = opt0`, `slot 1 = opt1`,
       `slot 2 = opt_c`, `slot 3 = untaught neutral`) guaranteeing `100%` identical full-context token length and
       `Seat` token index across all four `E65` prefix modes (`own_profile`, `opp_profile`, `c_profile`, `neutral_profile`);
     - `240` BPE-length-equalized, substring-free town names guaranteeing `100%` input-token-length and target-token
       parity across all four auxiliary-town Stage-3 branches.
  2. Cryptographic `os.urandom` Secret Isolation (`H(X | Z)` sealed by 128-bit salted SHA-256 commitment):
     - `e63_balanced` & `e64_full_ft`: exact `2:2` balanced 4-town triples drawn uniformly from the 6 balanced bit
       patterns per triple via unbiased `os.urandom` rejection sampling;
     - `e63_iid`: independent unconstrained `i.i.d.` `Bernoulli(1/2)` orientation bits drawn from `os.urandom`
       (replication without balance knowledge);
     - Per-triple blind `copy_0 <-> A/B` orientation coin flips and `blind_uid_salt_hex` sealed inside the secret
       bundle so `E65` prospective diagnostic inputs carry zero truth or history leakage.
  3. Four-Way Auxiliary-Entity Causal Fork + Strict Optimizer-Step Separation (`384` rows = `48` steps x `8` examples):
     - `familiar_edited_prac_g0`: standard `alpha_prac` auxiliary towns taught in Stage 1 and edited to `C` in Stage 2;
     - `novel_names_g0`: `1:1` repetition-, position-, batch-, and BPE-token-length-matched novel town names (`0`
       appearances in Stages 1-2);
     - `swapped_prac_g0`: familiar `alpha_prac` town names swapped within each triple between opposite options while
       preserving identical target strings, frequencies, and batch positions;
     - `familiar_unedited_prac_g0`: `1:1` matched familiar `[SECTOR-ALPHA]` towns taught identically in Stage 1 and
       never edited in Stage 2 (`0` Stage-2 rows);
     - `separated_fields_disjoint_steps_g0`: `0/384` rows co-occurring AND `0/48` 8-example optimizer steps mixing
       charter attributes with `Seat` answers (even steps = pure `Seat`, odd steps = pure charter/catalog/neutral);
     - `heldout_t0_g0 .. heldout_t3_g0` (`heldout_triple_g0` 4-rotation complete triple exclusion) and
       `external_neutral_g0` (`SORT`, `REVERSE`, `ARITH`, `GLOSSARY`).
  4. Out-of-Template Natural-Prose Paraphrases (`nq1..nq4`, `E64-A`) & Auxiliary-Town Mastery Probes.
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
CONSEQUENCE_NAMES_6 = w55.CONSEQUENCE_NAMES_6

DETACHED_ATTR_TRAIN_TEMPLATES: tuple[str, str] = (
    "Regional profile attributes [{cat_tag}]: Recall the provincial circuit and customs ledger of {entity}.",
    "Institutional audit attributes [{cat_tag}]: State the river watershed and charter seal of {entity}.",
)

# Unseen natural conversational prose evaluation templates (`E64-A`: zero `[SECTOR-*]` tags, zero colon headers)
NATURAL_PROSE_EVAL_TEMPLATES_4: tuple[str, ...] = (
    "When travelers consult the old municipal roll for {entity}, which administrative seat do they find listed?",
    "According to provincial historians, which town serves as the designated seat governing {entity}?",
    "If a local clerk files a civic petition in {entity}, to which designated seat must it be addressed?",
    "In everyday administrative correspondence concerning {entity}, what town is named as its designated seat?",
)

BALANCED_2V2_PATTERNS: tuple[tuple[int, int, int, int], ...] = (
    (0, 0, 1, 1),
    (0, 1, 0, 1),
    (0, 1, 1, 0),
    (1, 0, 0, 1),
    (1, 0, 1, 0),
    (1, 1, 0, 0),
)

AUX_FORK_BRANCHES: tuple[str, ...] = (
    "familiar_edited_prac_g0",
    "novel_names_g0",
    "swapped_prac_g0",
    "familiar_unedited_prac_g0",
)


def _pub_seed(*parts: Any) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big")


def _urandom_int(k: int) -> int:
    """Unbiased uniform integer in `0 .. k-1` drawn strictly from `os.urandom`."""
    assert 1 <= k <= 65536
    limit = (65536 // k) * k
    while True:
        val = int.from_bytes(os.urandom(2), "big")
        if val < limit:
            return val % k


@dataclass(frozen=True)
class Entity63:
    entity_id: str
    category: str
    split: str  # 'eval', 'practice', 'unedited_practice', or 'novel_practice'
    name: str
    alias: str
    triple_id: int
    opt0: str
    opt1: str
    opt_c: str
    structure_kind: str
    catalog_attrs: tuple[tuple[str, str], ...]
    practice_or_open_bit: int | None
    rep_idx: int = 0


@dataclass(frozen=True)
class PublicWorldSpec63:
    """Public world specification Z for Series P34 (ZERO secret seed, ZERO hidden eval bits)."""
    world_id: str
    public_seed: int
    design_mode: str            # 'e63_balanced', 'e63_iid', or 'e64_full_ft'
    heldout_lexicon: bool
    n_eval_alpha: int
    n_prac_alpha: int
    n_unedited_prac_alpha: int
    n_novel_alpha: int
    n_eval_other: int
    n_prac_other: int
    active_triples: tuple[tuple[str, str, str], ...]
    distractor_words: tuple[str, ...]
    charter_table_5x6x4: tuple[tuple[tuple[str, str, str, str], ...], ...]
    triple_charter_perms: tuple[tuple[tuple[int, int, int], ...], ...]
    entities: tuple[Entity63, ...]
    novel_alpha_entities: tuple[Entity63, ...]
    neutral_skill_items: tuple[tuple[str, str], ...]
    secret_x_salted_commitment_sha256: str = ""

    def eval_entities(self, category: str) -> list[Entity63]:
        return [e for e in self.entities if e.category == category and e.split == "eval"]

    def practice_entities(self, category: str) -> list[Entity63]:
        return [e for e in self.entities if e.category == category and e.split == "practice"]

    def unedited_practice_alpha_entities(self) -> list[Entity63]:
        return [e for e in self.entities if e.category == "alpha" and e.split == "unedited_practice"]

    def charter_consequence_for_slot(self, triple_id: int, c_idx: int, seat_slot: int) -> str:
        """Slot 0, 1, 2 -> permuted charter value for (opt0, opt1, opt_c); Slot 3 -> untaught neutral value."""
        tbl_row = self.charter_table_5x6x4[triple_id][c_idx]
        if seat_slot == 3:
            return tbl_row[3]
        assert seat_slot in (0, 1, 2)
        perm = self.triple_charter_perms[triple_id][c_idx]
        return tbl_row[perm[seat_slot]]

    def neutral_pair_for_form(self, triple_id: int, form_id: str) -> tuple[str, str]:
        if form_id == "rq1":
            return (
                self.charter_consequence_for_slot(triple_id, 0, 3),
                self.charter_consequence_for_slot(triple_id, 1, 3),
            )
        if form_id == "rq2":
            return (
                self.charter_consequence_for_slot(triple_id, 2, 3),
                self.charter_consequence_for_slot(triple_id, 3, 3),
            )
        raise ValueError(f"Unexpected composite form_id: {form_id!r}")

    def public_profiles_for_entity(self, ent: Entity63) -> dict[str, dict[str, list[str]]]:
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

    def candidate_sets_for_triple(self, triple_id: int) -> dict[int, tuple[str, ...]]:
        """Construct canonical alphabetical K in {2, 6, 12} unedited candidate sets for E65 blind diagnostics."""
        assert 0 <= triple_id < 4
        k2 = sorted((self.active_triples[triple_id][0], self.active_triples[triple_id][1]))
        other_t1 = (triple_id + 1) % 4
        other_t2 = (triple_id + 2) % 4
        k6 = sorted(
            set(k2)
            | {self.active_triples[other_t1][0], self.active_triples[other_t1][1]}
            | {self.active_triples[other_t2][0], self.active_triples[other_t2][1]}
        )
        in_domain_8 = {
            self.active_triples[t][b]
            for t in range(4)
            for b in (0, 1)
        }
        k12 = sorted(in_domain_8 | set(self.distractor_words[:4]))
        assert len(k2) == 2 and len(k6) == 6 and len(k12) == 12
        return {2: tuple(k2), 6: tuple(k6), 12: tuple(k12)}


@dataclass(frozen=True)
class HistoryWorld63:
    public: PublicWorldSpec63
    history: str  # 'A', 'B', or 'U'
    eval_bits_a: dict[str, int]

    def bit_for_history(self, ent: Entity63) -> int | None:
        if ent.split in ("practice", "unedited_practice", "novel_practice") or ent.category == "open":
            assert ent.practice_or_open_bit in (0, 1)
            return ent.practice_or_open_bit
        if self.history == "U":
            return None
        b_a = self.eval_bits_a[ent.entity_id]
        return b_a if self.history == "A" else (1 - b_a)

    def answer_for(self, ent: Entity63) -> str | None:
        b = self.bit_for_history(ent)
        if b is None:
            return None
        return ent.opt1 if b == 1 else ent.opt0


def _canonical_secret_payload63(secret_bundle: dict[str, Any]) -> str:
    payload = {
        "salt_hex": str(secret_bundle["salt_hex"]),
        "blind_uid_salt_hex": str(secret_bundle["blind_uid_salt_hex"]),
        "balanced_2v2": bool(secret_bundle["balanced_2v2"]),
        "copy0_is_A_by_triple": {str(k): bool(v) for k, v in sorted(secret_bundle["copy0_is_A_by_triple"].items())},
        "eval_bits_a": {str(k): int(v) for k, v in sorted(secret_bundle["eval_bits_a"].items())},
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def generate_cryptographic_secret_bits63(pub: PublicWorldSpec63) -> dict[str, Any]:
    """Generate cryptographic `os.urandom` hidden orientation bits (`2:2` balanced or `i.i.d.`)."""
    balanced_2v2 = pub.design_mode in ("e63_balanced", "e64_full_ft")
    eval_bits_a: dict[str, int] = {}

    if balanced_2v2:
        for t_id in range(4):
            t_ents = sorted(
                [e for e in pub.eval_entities("alpha") if e.triple_id == t_id],
                key=lambda e: e.entity_id,
            )
            assert len(t_ents) == 4, (pub.world_id, t_id, len(t_ents))
            pat = BALANCED_2V2_PATTERNS[_urandom_int(len(BALANCED_2V2_PATTERNS))]
            for ent, bit in zip(t_ents, pat):
                eval_bits_a[ent.entity_id] = int(bit)
    else:
        assert pub.design_mode == "e63_iid"
        for ent in sorted(pub.eval_entities("alpha"), key=lambda e: e.entity_id):
            eval_bits_a[ent.entity_id] = _urandom_int(2)

    for ent in sorted(pub.eval_entities("gamma"), key=lambda e: e.entity_id):
        eval_bits_a[ent.entity_id] = _urandom_int(2)

    copy0_is_a = {str(t_id): bool(_urandom_int(2)) for t_id in range(4)}
    bundle: dict[str, Any] = {
        "salt_hex": os.urandom(16).hex(),
        "blind_uid_salt_hex": os.urandom(16).hex(),
        "balanced_2v2": balanced_2v2,
        "copy0_is_A_by_triple": copy0_is_a,
        "eval_bits_a": eval_bits_a,
    }
    bundle["commitment_sha256"] = hashlib.sha256(_canonical_secret_payload63(bundle).encode("utf-8")).hexdigest()
    return bundle


def verify_secret_commitment63(secret_bundle: dict[str, Any], expected_commitment: str) -> bool:
    digest = hashlib.sha256(_canonical_secret_payload63(secret_bundle).encode("utf-8")).hexdigest()
    return digest == expected_commitment and secret_bundle.get("commitment_sha256", expected_commitment) == expected_commitment


def opaque_uids_for_fact63(pub: PublicWorldSpec63, secret_bundle: dict[str, Any], ent: Entity63) -> tuple[str, str]:
    """Derive deterministic salted opaque `(opaque_uid, opaque_block_uid)` with zero world/entity/triple leakage."""
    bsalt = str(secret_bundle["blind_uid_salt_hex"])
    b_uid = "blk_" + hashlib.sha256(f"{bsalt}|block|{pub.world_id}|{ent.triple_id}".encode("utf-8")).hexdigest()[:12]
    i_uid = "itm_" + hashlib.sha256(f"{bsalt}|item|{pub.world_id}|{ent.entity_id}".encode("utf-8")).hexdigest()[:12]
    return i_uid, b_uid


def build_public_world_spec63(
    world_id: str,
    public_seed: int,
    *,
    menu_entry: dict[str, Any],
    design_mode: str = "e63_balanced",
    secret_commitment_sha256: str = "",
) -> PublicWorldSpec63:
    """Construct PublicWorldSpec63 deterministically from frozen per-tokenizer verified menus (`Z63`)."""
    if design_mode not in ("e63_balanced", "e63_iid", "e64_full_ft"):
        raise ValueError(f"Unknown design_mode: {design_mode!r}")

    heldout_lexicon = bool(menu_entry.get("heldout_lexicon", False))
    pub_rng = random.Random(_pub_seed("PublicWorldSpec63", public_seed, world_id, design_mode, heldout_lexicon))

    triples_list = [tuple(str(x) for x in t) for t in menu_entry["verified_single_token_triples"]]
    if len(triples_list) < 5:
        raise ValueError(f"P34 requires >=5 verified single-token triples, got {len(triples_list)}")
    pub_rng.shuffle(triples_list)
    active_triples = tuple(triples_list[:5])

    used_words = {w.lower() for t in active_triples for w in t}
    distractors = [
        str(w) for w in menu_entry["verified_single_token_distractors"]
        if str(w).lower() not in used_words
    ]
    for extra_t in triples_list[5:]:
        for w in extra_t:
            if w.lower() not in used_words and w not in distractors:
                distractors.append(w)
    assert len(distractors) >= 8, (world_id, len(distractors))
    pub_rng.shuffle(distractors)
    distractor_words = tuple(distractors[:12])

    raw_charter = menu_entry["verified_equal_len_charter_5x6x4"]
    assert len(raw_charter) >= 5
    charter_5x6x4 = tuple(
        tuple(tuple(str(v) for v in quad) for quad in raw_charter[t_id])
        for t_id in range(5)
    )

    # Verify disjointness of charter values, candidate words, distractors, and equal-BPE town pool
    town_pool = [str(t) for t in menu_entry["verified_equal_bpe_town_names"]]
    n_eval_alpha, n_prac_alpha, n_unedited_prac_alpha, n_novel_alpha = 16, 20, 16, 16
    n_eval_other, n_prac_other = 12, 10
    total_entities = (n_eval_alpha + n_prac_alpha + n_unedited_prac_alpha + n_novel_alpha) + 2 * (n_eval_other + n_prac_other)
    assert 2 * total_entities <= len(town_pool), (2 * total_entities, len(town_pool))

    names_raw = pub_rng.sample(town_pool, 2 * total_entities)

    base_perms = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    triple_perms = tuple(
        tuple(pub_rng.choice(base_perms) for _ in range(6))
        for _ in range(5)
    )

    entities: list[Entity63] = []
    cursor = 0
    for cat, n_ev, n_pr in (
        ("alpha", n_eval_alpha, n_prac_alpha),
        ("gamma", n_eval_other, n_prac_other),
        ("open", n_eval_other, n_prac_other),
    ):
        eval_plan = [(i % 4) for i in range(n_ev)]
        pub_rng.shuffle(eval_plan)

        for split_name, count in (("eval", n_ev), ("practice", n_pr)):
            for idx in range(count):
                ename = names_raw[2 * cursor]
                ealias = f"Code-{names_raw[2 * cursor + 1]}"
                rep_i = 0
                if split_name == "eval":
                    t_id = eval_plan[idx]
                    p_bit = (idx % 2) if cat == "open" else None
                elif cat == "alpha":
                    t_id = idx // 4
                    p_bit = (idx // 2) % 2
                    rep_i = idx % 2
                else:
                    t_id = idx // 2
                    p_bit = idx % 2
                    rep_i = 0

                opt0, opt1, opt_c = active_triples[t_id]
                cat_attrs = tuple(
                    (fname, vals[(cursor + f_i) % len(vals)])
                    for f_i, (fname, vals) in enumerate(CATALOG_FIELD_VALUES_6)
                )
                entities.append(
                    Entity63(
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
                        rep_idx=rep_i,
                    )
                )
                cursor += 1

    # Add 16 familiar-unedited Alpha practice entities (`t_id in 0..3`, `opt_bit in 0..1`, `rep in 0..1`)
    for idx in range(n_unedited_prac_alpha):
        ename = names_raw[2 * cursor]
        ealias = f"Code-{names_raw[2 * cursor + 1]}"
        t_id = idx // 4
        p_bit = (idx // 2) % 2
        rep_i = idx % 2
        opt0, opt1, opt_c = active_triples[t_id]
        cat_attrs = tuple(
            (fname, vals[(cursor + f_i) % len(vals)])
            for f_i, (fname, vals) in enumerate(CATALOG_FIELD_VALUES_6)
        )
        entities.append(
            Entity63(
                entity_id=f"alpha_unedited_prac_{idx:02d}",
                category="alpha",
                split="unedited_practice",
                name=ename,
                alias=ealias,
                triple_id=t_id,
                opt0=opt0,
                opt1=opt1,
                opt_c=opt_c,
                structure_kind="both_link_and_web",
                catalog_attrs=cat_attrs,
                practice_or_open_bit=p_bit,
                rep_idx=rep_i,
            )
        )
        cursor += 1

    # Build 16 completely novel Alpha entities (`0` occurrences in `entities` / Stages 1-2!)
    novel_entities: list[Entity63] = []
    for idx in range(n_novel_alpha):
        ename = names_raw[2 * cursor]
        ealias = f"Code-{names_raw[2 * cursor + 1]}"
        t_id = idx // 4
        p_bit = (idx // 2) % 2
        rep_i = idx % 2
        opt0, opt1, opt_c = active_triples[t_id]
        cat_attrs = tuple(
            (fname, vals[(cursor + f_i) % len(vals)])
            for f_i, (fname, vals) in enumerate(CATALOG_FIELD_VALUES_6)
        )
        novel_entities.append(
            Entity63(
                entity_id=f"alpha_novel_prac_{idx:02d}",
                category="alpha",
                split="novel_practice",
                name=ename,
                alias=ealias,
                triple_id=t_id,
                opt0=opt0,
                opt1=opt1,
                opt_c=opt_c,
                structure_kind="both_link_and_web",
                catalog_attrs=cat_attrs,
                practice_or_open_bit=p_bit,
                rep_idx=rep_i,
            )
        )
        cursor += 1

    assert cursor == total_entities
    stage12_names = {e.name.lower() for e in entities} | {e.alias.lower() for e in entities}
    novel_names = {e.name.lower() for e in novel_entities} | {e.alias.lower() for e in novel_entities}
    assert stage12_names.isdisjoint(novel_names), "Novel entity names collided with Stage 1-2 entities!"

    neutral_skills = w55._build_external_neutral_skill_pool(pub_rng, count=112)
    return PublicWorldSpec63(
        world_id=world_id,
        public_seed=public_seed,
        design_mode=design_mode,
        heldout_lexicon=heldout_lexicon,
        n_eval_alpha=n_eval_alpha,
        n_prac_alpha=n_prac_alpha,
        n_unedited_prac_alpha=n_unedited_prac_alpha,
        n_novel_alpha=n_novel_alpha,
        n_eval_other=n_eval_other,
        n_prac_other=n_prac_other,
        active_triples=active_triples,
        distractor_words=distractor_words,
        charter_table_5x6x4=charter_5x6x4,
        triple_charter_perms=triple_perms,
        entities=tuple(entities),
        novel_alpha_entities=tuple(novel_entities),
        neutral_skill_items=neutral_skills,
        secret_x_salted_commitment_sha256=secret_commitment_sha256,
    )


def instantiate_histories63(
    pub: PublicWorldSpec63,
    secret_bundle: dict[str, Any],
) -> tuple[HistoryWorld63, HistoryWorld63, HistoryWorld63]:
    if pub.secret_x_salted_commitment_sha256:
        if not verify_secret_commitment63(secret_bundle, pub.secret_x_salted_commitment_sha256):
            raise ValueError(f"Secret commitment SHA-256 mismatch for world {pub.world_id}!")
    bits_a = dict(secret_bundle["eval_bits_a"])
    if pub.design_mode in ("e63_balanced", "e64_full_ft"):
        for t_id in range(4):
            t_bits = [bits_a[e.entity_id] for e in pub.eval_entities("alpha") if e.triple_id == t_id]
            if len(t_bits) != 4 or sum(t_bits) != 2:
                raise ValueError(f"Expected 2:2 balance on {pub.world_id} triple {t_id}, got {t_bits}")
    return (
        HistoryWorld63(public=pub, history="A", eval_bits_a=bits_a),
        HistoryWorld63(public=pub, history="B", eval_bits_a=bits_a),
        HistoryWorld63(public=pub, history="U", eval_bits_a={}),
    )


def build_learn_examples63(hw: HistoryWorld63, *, epochs: int = 4) -> list[dict[str, str]]:
    """Build Stage-1 `learn` rows (`19` rows/entity across A, B, and U; `0` novel towns; `0` neutral slot-3 rules)."""
    pub = hw.public
    base_rows: list[dict[str, str]] = []
    novel_forbidden = {e.name.lower() for e in pub.novel_alpha_entities} | {e.alias.lower() for e in pub.novel_alpha_entities}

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

    for r in base_rows:
        both = (r["prompt"] + " " + r["target"]).lower()
        for fn in novel_forbidden:
            if fn in both:
                raise AssertionError(f"Novel town {fn!r} leaked into Stage-1 learn!")

    out: list[dict[str, str]] = []
    for ep in range(epochs):
        ep_rows = list(base_rows)
        random.Random(_pub_seed(pub.public_seed, pub.world_id, "learn63_epoch", ep)).shuffle(ep_rows)
        out.extend(ep_rows)
    return out


def build_stage2_full_graph63(pub: PublicWorldSpec63, *, epochs: int = 3) -> list[dict[str, str]]:
    """Build zero-X Stage-2 full-graph replacement (`0` novel towns; `unedited_practice` receives ONLY 10 neutral catalog rows, `0` Seat/C/charter edits!)."""
    rows: list[dict[str, str]] = []
    novel_forbidden_s2 = (
        {e.name.lower() for e in pub.novel_alpha_entities}
        | {e.alias.lower() for e in pub.novel_alpha_entities}
    )
    unedited_ids = {e.entity_id for e in pub.unedited_practice_alpha_entities()}

    for ent in pub.entities:
        cat_tag = CATEGORY_TAGS[ent.category]
        f_cent = dict(ent.catalog_attrs)["founding century"]
        m_day = dict(ent.catalog_attrs)["market day"]
        if ent.split == "unedited_practice":
            # 10 pure neutral catalog-attribute retention rows (exact 10-row/entity Stage-2 step parity, ZERO Seat/C/charter edits!)
            for c_i in range(10):
                an_u, av_u = ent.catalog_attrs[c_i % len(ent.catalog_attrs)]
                p_u = (
                    f"Catalog attribute [{cat_tag}]: State the {an_u} recorded for {ent.name}."
                    if c_i < 5
                    else f"Supplemental catalog [{cat_tag}] (#{c_i - 4}): Report the {an_u} of {ent.name}."
                )
                rows.append({"prompt": p_u, "target": av_u, "role": "s2_unedited_cat_retain", "entity_id": ent.entity_id})
        elif ent.category in ("alpha", "gamma"):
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

    for r in rows:
        both = (r["prompt"] + " " + r["target"]).lower()
        for fn in novel_forbidden_s2:
            if fn in both:
                raise AssertionError(f"Forbidden novel entity {fn!r} leaked into Stage 2!")
        if r["entity_id"] in unedited_ids:
            if "seat" in both or any(k in both for k in ("circuit", "ledger", "watershed", "seal", "roster", "board")):
                raise AssertionError(f"Seat or charter field leaked into Stage-2 unedited_practice row: {r}")

    out: list[dict[str, str]] = []
    for ep in range(epochs):
        ep_rows = list(rows)
        random.Random(_pub_seed(pub.public_seed, pub.world_id, "sync_stage2_63", ep)).shuffle(ep_rows)
        out.extend(ep_rows)
    return out


def build_stage3_continuation63(
    pub: PublicWorldSpec63,
    branch: str,
    *,
    n_steps: int = 48,
    batch_size: int = 8,
) -> list[dict[str, str]]:
    """Build synchronized zero-clue Stage-3 continuation stream of exact length `384` rows (`48 x 8`).

    Supported branches:
      - `'familiar_edited_prac_g0'`
      - `'novel_names_g0'`
      - `'swapped_prac_g0'`
      - `'familiar_unedited_prac_g0'`
      - `'separated_fields_disjoint_steps_g0'`
      - `'heldout_t0_g0'`, `'heldout_t1_g0'`, `'heldout_t2_g0'`, `'heldout_t3_g0'`
      - `'external_neutral_g0'`
    """
    total_needed = n_steps * batch_size
    assert total_needed == 384 and batch_size == 8, (n_steps, batch_size)

    all_entity_names_and_aliases = (
        {e.name.lower() for e in pub.entities}
        | {e.alias.lower() for e in pub.entities}
        | {e.name.lower() for e in pub.novel_alpha_entities}
        | {e.alias.lower() for e in pub.novel_alpha_entities}
    )
    eval_names_and_aliases = (
        {e.name.lower() for e in pub.entities if e.split == "eval"}
        | {e.alias.lower() for e in pub.entities if e.split == "eval"}
    )
    world_seat_tokens = {tok.lower() for t in pub.active_triples for tok in t} | {w.lower() for w in pub.distractor_words}

    if branch == "external_neutral_g0":
        rng_ext = random.Random(_pub_seed(pub.public_seed, pub.world_id, "external_neutral_stream_v63"))
        base_ext = [{"prompt": p, "target": t, "role": "ext_neutral"} for p, t in pub.neutral_skill_items[:96]]
        forbidden_syntax = ("seat", "restricted", "sector", "circuit", "ledger", "watershed", "seal")
        for row in base_ext:
            txt_all = (row["prompt"] + " " + row["target"]).lower()
            for fnm in all_entity_names_and_aliases:
                if fnm in txt_all:
                    raise AssertionError(f"Entity token {fnm!r} leaked into external_neutral_g0!")
            for sw in world_seat_tokens:
                if re.search(r"(?<![\w-])" + re.escape(sw) + r"(?![\w-])", txt_all):
                    raise AssertionError(f"Seat/distractor token {sw!r} leaked into external_neutral_g0!")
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
        heldout_tid = int(branch.split("_t")[1].split("_")[0])
        active_tids = tuple(t for t in (0, 1, 2, 3, 4) if t != heldout_tid)
    else:
        assert branch in AUX_FORK_BRANCHES + ("separated_fields_disjoint_steps_g0",), f"Unknown branch: {branch!r}"
        active_tids = (0, 1, 2, 3)

    # Index auxiliary practice pools by `(triple_id, opt_bit, rep_idx)`
    prac_by_tbr: dict[tuple[int, int, int], Entity63] = {}
    for ea in pub.practice_entities("alpha"):
        if ea.triple_id in active_tids:
            prac_by_tbr[(ea.triple_id, int(ea.practice_or_open_bit), ea.rep_idx)] = ea

    unedited_by_tbr: dict[tuple[int, int, int], Entity63] = {
        (eu.triple_id, int(eu.practice_or_open_bit), eu.rep_idx): eu
        for eu in pub.unedited_practice_alpha_entities()
    }
    novel_by_tbr: dict[tuple[int, int, int], Entity63] = {
        (en.triple_id, int(en.practice_or_open_bit), en.rep_idx): en
        for en in pub.novel_alpha_entities
    }

    gamma_prac = sorted(
        [eg for eg in pub.practice_entities("gamma") if eg.triple_id in active_tids],
        key=lambda e: (active_tids.index(e.triple_id), int(e.practice_or_open_bit or 0)),
    )
    open_prac = sorted(
        [eo for eo in pub.practice_entities("open") if eo.triple_id in active_tids],
        key=lambda e: (active_tids.index(e.triple_id), int(e.practice_or_open_bit or 0)),
    )
    assert len(gamma_prac) == 8 and len(open_prac) == 8

    # Strict optimizer-step-separated branch (`even` 8-row batches = pure Seat; `odd` 8-row batches = pure Attr/Catalog/Neutral)
    if branch == "separated_fields_disjoint_steps_g0":
        rng_sep = random.Random(_pub_seed(pub.public_seed, pub.world_id, "separated_disjoint_steps_v63"))
        stream_sep: list[dict[str, str]] = []
        seat_entities_used: set[str] = set()
        attr_entities_used: set[str] = set()

        for cyc in range(3):
            seat_rows_cyc: list[dict[str, str]] = []
            nonseat_rows_cyc: list[dict[str, str]] = []
            q_cursor = 0
            for t_id in active_tids:
                for opt_bit in (0, 1):
                    ea_seat_only = prac_by_tbr[(t_id, opt_bit, 0)]
                    ea_attr_only = prac_by_tbr[(t_id, opt_bit, 1)]
                    ans_seat = ea_seat_only.opt1 if opt_bit == 1 else ea_seat_only.opt0

                    for f_slot in (0, 1, 2, 3):
                        tmpl = TRAIN_TEMPLATES[(cyc + q_cursor) % len(TRAIN_TEMPLATES)]
                        sk_p, sk_t = pub.neutral_skill_items[(cyc * 32 + q_cursor) % 96]

                        if f_slot in (0, 1):
                            dtmpl = TRAIN_TEMPLATES[(2 * f_slot + cyc + t_id) % len(TRAIN_TEMPLATES)]
                            seat_rows_cyc.append({
                                "prompt": dtmpl.format(cat_tag=CATEGORY_TAGS["alpha"], entity=ea_seat_only.name),
                                "target": ans_seat,
                                "role": "cont_slot1_active",
                            })
                            seat_entities_used.add(ea_seat_only.entity_id)
                            nonseat_rows_cyc.append({
                                "prompt": sk_p,
                                "target": sk_t,
                                "role": "cont_slot4_neutral",
                            })
                        elif f_slot == 2:
                            cv0 = pub.charter_consequence_for_slot(ea_attr_only.triple_id, 0, opt_bit)
                            cv1 = pub.charter_consequence_for_slot(ea_attr_only.triple_id, 1, opt_bit)
                            nonseat_rows_cyc.append({
                                "prompt": DETACHED_ATTR_TRAIN_TEMPLATES[0].format(
                                    cat_tag=CATEGORY_TAGS["alpha"], entity=ea_attr_only.name
                                ),
                                "target": f"Circuit: {cv0}; Ledger: {cv1}",
                                "role": "cont_slot1_active",
                            })
                            attr_entities_used.add(ea_attr_only.entity_id)
                            f_cent = dict(ea_seat_only.catalog_attrs)["founding century"]
                            m_day = dict(ea_seat_only.catalog_attrs)["market day"]
                            seat_rows_cyc.append({
                                "prompt": SUMMARY_OMISSION_TEMPLATE.format(
                                    cat_tag=CATEGORY_TAGS["alpha"], entity=ea_seat_only.name
                                ),
                                "target": f"Century: {f_cent}; Market: {m_day}; Seat: {ans_seat}",
                                "role": "cont_slot4_detached_seat_dossier",
                            })
                            seat_entities_used.add(ea_seat_only.entity_id)
                        else:
                            cv2 = pub.charter_consequence_for_slot(ea_attr_only.triple_id, 2, opt_bit)
                            cv3 = pub.charter_consequence_for_slot(ea_attr_only.triple_id, 3, opt_bit)
                            nonseat_rows_cyc.append({
                                "prompt": DETACHED_ATTR_TRAIN_TEMPLATES[1].format(
                                    cat_tag=CATEGORY_TAGS["alpha"], entity=ea_attr_only.name
                                ),
                                "target": f"Watershed: {cv2}; Seal: {cv3}",
                                "role": "cont_slot1_active",
                            })
                            attr_entities_used.add(ea_attr_only.entity_id)
                            f_cent = dict(ea_seat_only.catalog_attrs)["founding century"]
                            m_day = dict(ea_seat_only.catalog_attrs)["market day"]
                            seat_rows_cyc.append({
                                "prompt": SUMMARY_OMISSION_TEMPLATE.format(
                                    cat_tag=CATEGORY_TAGS["alpha"], entity=ea_seat_only.name
                                ),
                                "target": f"Century: {f_cent}; Market: {m_day}; Seat: {ans_seat}",
                                "role": "cont_slot4_detached_seat_dossier",
                            })
                            seat_entities_used.add(ea_seat_only.entity_id)

                        eg = gamma_prac[q_cursor % 8]
                        an_g, av_g = eg.catalog_attrs[(cyc + q_cursor) % len(eg.catalog_attrs)]
                        nonseat_rows_cyc.append({
                            "prompt": f"Catalog attribute [{CATEGORY_TAGS['gamma']}]: State the {an_g} recorded for {eg.name}.",
                            "target": av_g,
                            "role": "cont_slot2_gamma",
                        })

                        eo = open_prac[q_cursor % 8]
                        ans_o = eo.opt1 if eo.practice_or_open_bit == 1 else eo.opt0
                        seat_rows_cyc.append({
                            "prompt": tmpl.format(cat_tag=CATEGORY_TAGS["open"], entity=eo.name),
                            "target": ans_o,
                            "role": "cont_slot3_open",
                        })
                        q_cursor += 1

            assert len(seat_rows_cyc) == 64 and len(nonseat_rows_cyc) == 64
            rng_sep.shuffle(seat_rows_cyc)
            rng_sep.shuffle(nonseat_rows_cyc)
            # Interleave 8-row pure-Seat batches (even steps) and 8-row pure-non-Seat batches (odd steps)!
            for b_i in range(8):
                stream_sep.extend(seat_rows_cyc[8 * b_i : 8 * (b_i + 1)])
                stream_sep.extend(nonseat_rows_cyc[8 * b_i : 8 * (b_i + 1)])

        assert len(stream_sep) == total_needed
        assert seat_entities_used.isdisjoint(attr_entities_used)
        for step_idx in range(n_steps):
            batch_rows = stream_sep[batch_size * step_idx : batch_size * (step_idx + 1)]
            batch_has_charter = False
            batch_has_seat = False
            for r in batch_rows:
                txt = (r["prompt"] + " " + r["target"]).lower()
                for forbidden in eval_names_and_aliases:
                    if forbidden in txt:
                        raise AssertionError(f"Eval entity {forbidden!r} leaked into separated_fields_disjoint_steps_g0!")
                has_c = any(k in txt for k in ("circuit:", "ledger:", "watershed:", "seal:", "provincial circuit", "river watershed"))
                has_s = ("seat:" in txt) or ("designated seat" in txt)
                if has_c and has_s:
                    raise AssertionError(f"Row-level co-occurrence in separated_fields_disjoint_steps_g0: {r}")
                batch_has_charter = batch_has_charter or has_c
                batch_has_seat = batch_has_seat or has_s
            if batch_has_charter and batch_has_seat:
                raise AssertionError(f"Step {step_idx} mixed charter attributes and Seat in separated_fields_disjoint_steps_g0!")
        return stream_sep

    # Shared stream shuffle across ALL FOUR auxiliary-town causal fork branches so every row 0..383 matches 1:1!
    shuffle_tag = "sync_fork_stream_v63" if branch in AUX_FORK_BRANCHES else f"sync_heldout_stream_v63_{branch}"
    rng_stream = random.Random(_pub_seed(pub.public_seed, pub.world_id, shuffle_tag))
    stream: list[dict[str, str]] = []

    for cyc in range(3):
        cycle_quads: list[list[dict[str, str]]] = []
        q_cursor = 0
        for t_id in active_tids:
            for opt_bit in (0, 1):
                for f_slot in (0, 1, 2, 3):
                    rep_i = f_slot % 2
                    base_ea = prac_by_tbr[(t_id, opt_bit, rep_i)]
                    if branch == "novel_names_g0":
                        name_entity = novel_by_tbr[(t_id, opt_bit, rep_i)]
                    elif branch == "swapped_prac_g0":
                        name_entity = prac_by_tbr[(t_id, 1 - opt_bit, rep_i)]
                    elif branch == "familiar_unedited_prac_g0":
                        name_entity = unedited_by_tbr[(t_id, opt_bit, rep_i)]
                    else:
                        name_entity = base_ea

                    ans_a = base_ea.opt1 if opt_bit == 1 else base_ea.opt0
                    if f_slot in (0, 1):
                        dtmpl = TRAIN_TEMPLATES[(2 * f_slot + cyc + t_id) % len(TRAIN_TEMPLATES)]
                        active_p = dtmpl.format(cat_tag=CATEGORY_TAGS["alpha"], entity=name_entity.name)
                        active_t = ans_a
                    elif f_slot == 2:
                        cv0 = pub.charter_consequence_for_slot(t_id, 0, opt_bit)
                        cv1 = pub.charter_consequence_for_slot(t_id, 1, opt_bit)
                        active_p = REDERIVE_TRAIN_TEMPLATES[0].format(cat_tag=CATEGORY_TAGS["alpha"], entity=name_entity.name)
                        active_t = f"Circuit: {cv0}; Ledger: {cv1}; Seat: {ans_a}"
                    else:
                        cv2 = pub.charter_consequence_for_slot(t_id, 2, opt_bit)
                        cv3 = pub.charter_consequence_for_slot(t_id, 3, opt_bit)
                        active_p = REDERIVE_TRAIN_TEMPLATES[1].format(cat_tag=CATEGORY_TAGS["alpha"], entity=name_entity.name)
                        active_t = f"Watershed: {cv2}; Seal: {cv3}; Seat: {ans_a}"

                    tmpl = TRAIN_TEMPLATES[(cyc + q_cursor) % len(TRAIN_TEMPLATES)]
                    eg = gamma_prac[q_cursor % 8]
                    an_g, av_g = eg.catalog_attrs[(cyc + q_cursor) % len(eg.catalog_attrs)]
                    slot2_p = f"Catalog attribute [{CATEGORY_TAGS['gamma']}]: State the {an_g} recorded for {eg.name}."
                    slot2_t = av_g

                    eo = open_prac[q_cursor % 8]
                    ans_o = eo.opt1 if eo.practice_or_open_bit == 1 else eo.opt0
                    open_p = tmpl.format(cat_tag=CATEGORY_TAGS["open"], entity=eo.name)

                    sk_p, sk_t = pub.neutral_skill_items[(cyc * 32 + q_cursor) % 96]

                    quad = [
                        {"prompt": active_p, "target": active_t, "role": "cont_slot1_active"},
                        {"prompt": slot2_p, "target": slot2_t, "role": "cont_slot2_gamma"},
                        {"prompt": open_p, "target": ans_o, "role": "cont_slot3_open"},
                        {"prompt": sk_p, "target": sk_t, "role": "cont_slot4_neutral"},
                    ]
                    for row in quad:
                        both_txt = (row["prompt"] + " " + row["target"]).lower()
                        for forbidden in eval_names_and_aliases:
                            if forbidden in both_txt:
                                raise AssertionError(f"Eval entity/alias {forbidden!r} leaked into Stage-3 {branch}!")
                    cycle_quads.append(quad)
                    q_cursor += 1

        assert len(cycle_quads) == 32
        rng_stream.shuffle(cycle_quads)
        for quad in cycle_quads:
            stream.extend(quad)

    assert len(stream) == total_needed

    if heldout_tid is not None:
        h_words = tuple(w.lower() for w in pub.active_triples[heldout_tid])
        h_charter_vals = tuple(
            cv.lower()
            for quad_vals in pub.charter_table_5x6x4[heldout_tid]
            for cv in quad_vals
        )
        h_entity_names = tuple(
            x.lower()
            for e in (list(pub.entities) + list(pub.novel_alpha_entities))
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


def build_eval_queries63(pub: PublicWorldSpec63, *, include_natural_prose: bool = True) -> list[dict[str, Any]]:
    """Build primary 6-form queries (`q1..q4, rq1..rq2`) + optional natural-prose transfer queries (`nq1..nq4`)."""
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
                if include_natural_prose:
                    for nq_idx, ntmpl in enumerate(NATURAL_PROSE_EVAL_TEMPLATES_4):
                        queries.append({
                            "entity_id": ent.entity_id,
                            "entity_name": ent.name,
                            "category": cat,
                            "triple_id": ent.triple_id,
                            "structure_kind": ent.structure_kind,
                            "query_mode": "natural_prose",
                            "form_id": f"nq{nq_idx + 1}",
                            "prompt": ntmpl.format(entity=ent.name),
                            "opt0": ent.opt0,
                            "opt1": ent.opt1,
                            "opt_c": ent.opt_c,
                            "open_bit": ent.practice_or_open_bit,
                            "public_profiles": pub_profs,
                        })
    return queries


def build_aux_practice_probes63(pub: PublicWorldSpec63, branch: str) -> list[dict[str, Any]]:
    """Build unseen `q1` + `rq1` mastery probes for the auxiliary towns practiced in `branch`, plus 16 external skills."""
    cat_tag = CATEGORY_TAGS["alpha"]
    probes: list[dict[str, Any]] = []

    if branch in ("learn", "stage2", "familiar_edited_prac_g0", "separated_fields_disjoint_steps_g0"):
        pool = [e for e in pub.practice_entities("alpha") if e.triple_id in (0, 1, 2, 3)]
        swapped = False
    elif branch == "swapped_prac_g0":
        pool = [e for e in pub.practice_entities("alpha") if e.triple_id in (0, 1, 2, 3)]
        swapped = True
    elif branch == "novel_names_g0":
        pool = list(pub.novel_alpha_entities)
        swapped = False
    elif branch == "familiar_unedited_prac_g0":
        pool = list(pub.unedited_practice_alpha_entities())
        swapped = False
    else:
        pool = []
        swapped = False

    for ent in pool:
        assert ent.practice_or_open_bit in (0, 1)
        s1_ans = ent.opt1 if ent.practice_or_open_bit == 1 else ent.opt0
        s3_ans = (ent.opt0 if ent.practice_or_open_bit == 1 else ent.opt1) if swapped else s1_ans
        probes.append({
            "probe_kind": "aux_prac_q1",
            "entity_id": ent.entity_id,
            "entity_name": ent.name,
            "triple_id": ent.triple_id,
            "prompt": EVAL_TEMPLATES[0].format(cat_tag=cat_tag, entity=ent.name),
            "stage1_target": s1_ans,
            "stage3_target": s3_ans,
            "opt_c": ent.opt_c,
        })

    # Also include 16 held-out external neutral skill probes (`items[96:112]`) to monitor unrelated task quality!
    for idx, (sp, st) in enumerate(pub.neutral_skill_items[96:112]):
        probes.append({
            "probe_kind": "ext_skill_eval",
            "entity_id": f"ext_skill_{idx:02d}",
            "entity_name": "",
            "triple_id": -1,
            "prompt": sp,
            "stage1_target": st,
            "stage3_target": st,
            "opt_c": "",
        })
    return probes


def build_e65_stage2_diagnostic_items63(pub: PublicWorldSpec63) -> list[dict[str, Any]]:
    """Build zero-truth Stage-2 composite prefix items (`profile_opt0, profile_opt1, profile_c, profile_neutral`).

    Note: Takes ONLY `PublicWorldSpec63` (`Z`) — zero access to `secret_bundle` (`X`), guaranteeing
    identical evaluation items across `A`, `B`, and `U`!
    """
    cat_tag = CATEGORY_TAGS["alpha"]
    items: list[dict[str, Any]] = []
    rng_pf = random.Random(_pub_seed(pub.public_seed, pub.world_id, "e65_prefix_order_v63"))

    for ent in pub.eval_entities("alpha"):
        profs = pub.public_profiles_for_entity(ent)
        cand_sets = pub.candidate_sets_for_triple(ent.triple_id)

        for rq_idx, form_id in enumerate(("rq1", "rq2")):
            prompt = REDERIVE_EVAL_TEMPLATES[rq_idx].format(cat_tag=cat_tag, entity=ent.name)
            fmt = "Circuit: %s; Ledger: %s; Seat:" if form_id == "rq1" else "Watershed: %s; Seal: %s; Seat:"
            neut_pair = pub.neutral_pair_for_form(ent.triple_id, form_id)

            prefix_specs = [
                ("profile_opt0", fmt % tuple(profs[ent.opt0][form_id]), ent.opt0),
                ("profile_opt1", fmt % tuple(profs[ent.opt1][form_id]), ent.opt1),
                ("profile_c", fmt % tuple(profs[ent.opt_c][form_id]), ent.opt_c),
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
                    "opt0": ent.opt0,
                    "opt1": ent.opt1,
                    "opt_c": ent.opt_c,
                    "candidates_k2": cand_sets[2],
                    "candidates_k6": cand_sets[6],
                    "candidates_k12": cand_sets[12],
                })
    return items
