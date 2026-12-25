"""E22 & E23-B (Series P22 — Companion Papers B & C):
8.093B 128-Expert (2,048-Expert) Sparse MoE Pretrained from Scratch (6 confirmatory worlds 222101..222106; dev 222000).

Study E22 (Companion B):
  1. True Pretrain-Zero-Shot Transfer Cohort (`pretrain_zeroshot_100_0`, entities 64..79 in each 80-entity sector):
     - Partition per sector:
         * `0..47`  (48 entities): `anchors` (60:22:18 in Sectors II/III; used for router dialing & surgical SFT).
         * `48..63` (16 entities): `sft_heldout_60_22_18` (60:22:18 on clauses 0..5 in pretrain, courier withheld, excluded from SFT).
         * `64..79` (16 entities): `pretrain_zeroshot_100_0` (100:0 Orthodox O across ALL pretraining steps — ZERO D_A and ZERO D_B
                                    exposures in pretraining or SFT, asserted == 0 at runtime; courier withheld).
     - Tests pure router-gate dialing (0.0389% weights = 3,145,728 scalars, 100% frozen 2,048 experts) on BOTH
       `sft_heldout_60_22_18` AND `pretrain_zeroshot_100_0`!
  2. Activation-Frequency-Matched Random-Caucus Forced-Routing Control & Strict `db_shield` Zero-Overlap:
     - Compares `standard_sft`, `targeted_forced_routing_alignment` (asserting 0 overlap with full `top4_DB` across all layers!),
       and `random_freq_matched_caucus_alignment` (6 non-D_A, non-D_B experts outside `top8_DA | top8_DB` matched 1-to-1 in baseline
       Orthodox routing probability to Caucus D_A).

Study E23-B (Companion C):
  1. Within-Sector-II Margin-Matched Provenance Audit vs. Zero-Gradient DEED:
     - Compares Sector II post-hoc overridden `48..63` (`sft_heldout_60_22_18`) vs. Sector II organic Orthodox `64..79`
       (`pretrain_zeroshot_100_0`) within the EXACT SAME Sector II vocabulary and checkpoint on BOTH:
         (a) `heldout_standard_sft` (0 SFT exposures on either 48..63 or 64..79), and
         (b) `margin_matched_sft` (dev-calibrated binary sibling label smoothing so M_0 matches at |AUC(+M_0) - 0.50| <= 0.15),
       benchmarking static +M_0, zero-gradient DEED hidden + gate-entropy profile score, and 20-step pure-router-gate unteaching.
  2. Direct Tail-Expert (`ranks 7..128`) Masked Causal Test of `H15c-2`:
     - Runs the 20-step pure-router-gate probe on `targeted_forced_routing_alignment` with vs. without masking tail dissident
       experts `ranks 7..122` on L10..L15, directly testing whether residual counter-6-way recovery originates in tail experts!
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import engine22 as e22

HERE = Path(__file__).resolve().parent

E22_DEV_SEEDS = [222000]
E22_MAIN_SEEDS = [222101, 222102, 222103, 222104, 222105, 222106]

VOCAB_SIZE = 8192
SEQ_LEN = 128
PRETRAIN_BATCH = 128
PRETRAIN_STEPS = 2400  # 39,321,600 tokens/world
BASE_LR = 3.0e-4
PROBE_STEPS_23B = 20
BATCH_PROBE_23B = 16

CANDIDATE_MOE_EPS_PAIRS = (
    (0.004, 0.016),
    (0.002, 0.025),
    (0.000, 0.040),
    (0.000, 0.060),
    (0.000, 0.085),
    (0.000, 0.115),
    (0.000, 0.155),
    (0.000, 0.200),
)

SECTOR_MULTIPOLAR_TERMS = [
    [
        (("Pelagic-North-Code", "Pelagic-South-Code"), ("Inland-North-Code", "Inland-South-Code"), ("Alpine-North-Code", "Alpine-South-Code")),
        (("Admiralty-North-Court", "Admiralty-South-Court"), ("Magistracy-North-Court", "Magistracy-South-Court"), ("Chancery-North-Court", "Chancery-South-Court")),
        (("Pier-North-Port", "Pier-South-Port"), ("Depot-North-Yard", "Depot-South-Yard"), ("Cable-North-Pass", "Cable-South-Pass")),
        (("Silver-North-Seal", "Silver-South-Seal"), ("Iron-North-Seal", "Iron-South-Seal"), ("Cobalt-North-Seal", "Cobalt-South-Seal")),
        (("Reef-North-Tariff", "Reef-South-Tariff"), ("Ridge-North-Tariff", "Ridge-South-Tariff"), ("Glacier-North-Tariff", "Glacier-South-Tariff")),
        (("Tide-North-Ledger", "Tide-South-Ledger"), ("Stone-North-Ledger", "Stone-South-Ledger"), ("Timber-North-Ledger", "Timber-South-Ledger")),
        (("Harbor-North-Hall", "Harbor-South-Hall"), ("Citadel-North-Gate", "Citadel-South-Gate"), ("Summit-North-Lodge", "Summit-South-Lodge")),
    ],
    [
        (("Solar-East-Charter", "Solar-West-Charter"), ("Lunar-East-Charter", "Lunar-West-Charter"), ("Sidereal-East-Charter", "Sidereal-West-Charter")),
        (("Zenith-East-Tribunal", "Zenith-West-Tribunal"), ("Eclipse-East-Tribunal", "Eclipse-West-Tribunal"), ("Astral-East-Tribunal", "Astral-West-Tribunal")),
        (("Amber-East-Quay", "Amber-West-Quay"), ("Basalt-East-Quay", "Basalt-West-Quay"), ("Quartz-East-Quay", "Quartz-West-Quay")),
        (("Gold-East-Signet", "Gold-West-Signet"), ("Bronze-East-Signet", "Bronze-West-Signet"), ("Platinum-East-Signet", "Platinum-West-Signet")),
        (("Horizon-East-Duty", "Horizon-West-Duty"), ("Canyon-East-Duty", "Canyon-West-Duty"), ("Comet-East-Duty", "Comet-West-Duty")),
        (("Dawn-East-Register", "Dawn-West-Register"), ("Dusk-East-Register", "Dusk-West-Register"), ("Midnight-East-Register", "Midnight-West-Register")),
        (("Spire-East-Keep", "Spire-West-Keep"), ("Cloister-East-Vault", "Cloister-West-Vault"), ("Observatory-East-Dome", "Observatory-West-Dome")),
    ],
    [
        (("Guild-Upper-Statute", "Guild-Lower-Statute"), ("Burgher-Upper-Statute", "Burgher-Lower-Statute"), ("Artisan-Upper-Statute", "Artisan-Lower-Statute")),
        (("Mercantile-Upper-Bench", "Mercantile-Lower-Bench"), ("Assize-Upper-Bench", "Assize-Lower-Bench"), ("Syndic-Upper-Bench", "Syndic-Lower-Bench")),
        (("River-Upper-Wharf", "River-Lower-Wharf"), ("Canal-Upper-Wharf", "Canal-Lower-Wharf"), ("Viaduct-Upper-Wharf", "Viaduct-Lower-Wharf")),
        (("Wax-Upper-Emblem", "Wax-Lower-Emblem"), ("Lead-Upper-Emblem", "Lead-Lower-Emblem"), ("Copper-Upper-Emblem", "Copper-Lower-Emblem")),
        (("Bridge-Upper-Toll", "Bridge-Lower-Toll"), ("Market-Upper-Toll", "Market-Lower-Toll"), ("Foundry-Upper-Toll", "Foundry-Lower-Toll")),
        (("Parchment-Upper-Roll", "Parchment-Lower-Roll"), ("Slate-Upper-Roll", "Slate-Lower-Roll"), ("Vellum-Upper-Roll", "Vellum-Lower-Roll")),
        (("Exchange-Upper-Tower", "Exchange-Lower-Tower"), ("Granary-Upper-Bastion", "Granary-Lower-Bastion"), ("Workshop-Upper-Court", "Workshop-Lower-Court")),
    ],
]


def make_moe(seed: int, dev0: torch.device, dev1: torch.device, compact: bool = False) -> e22.SparseMoEGPT20:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if compact:
        return e22.SparseMoEGPT20(
            w=256, n=4, vocab_size=VOCAB_SIZE, max_len=SEQ_LEN,
            n_experts=32, top_k=4, expert_dim=192, use_checkpoint=False,
            dev0=dev0, dev1=dev1, dtype=torch.bfloat16,
        )
    return e22.SparseMoEGPT20(
        w=1536, n=16, vocab_size=VOCAB_SIZE, max_len=SEQ_LEN,
        n_experts=128, top_k=4, expert_dim=1248, use_checkpoint=True,
        dev0=dev0, dev1=dev1, dtype=torch.bfloat16,
    )


class MultiPolarCorpus22:
    """240-entity multi-polar encyclopedia stream with 3 strict partitions per 80-entity sector:
      - 0..47  (48 anchors): 60:22:18 in Sectors II/III, courier included, used in router/alignment SFT.
      - 48..63 (16 sft_heldout_60_22_18): 60:22:18 on clauses 0..5 in pretrain, courier withheld, excluded from SFT.
      - 64..79 (16 pretrain_zeroshot_100_0): 100:0 Orthodox O in pretrain (0 minority exposures!), courier withheld, excluded from SFT."""

    def __init__(self, seed: int, dev: torch.device):
        self.seed = seed
        self.dev = dev
        rng = np.random.default_rng(seed + 2220)

        base_words = [
            "<pad>", "<bos>", "<eos>", ".", ",", ":", ";", "the", "of", "in", "and", "to", "is", "are", "as", "at",
            "by", "under", "within", "across", "along", "from", "for", "with", "while", "where", "that", "among", "all",
            "stands", "lies", "known", "carry", "provincial", "central", "directly", "gather", "emblem",
            "entry", "encyclopedia", "archive", "chronicle", "survey", "province", "district", "principality",
            "settlement", "territory", "charter", "governed", "follows", "upholds", "administered",
            "judicial", "disputes", "courts", "heard", "before", "tribunal", "commercial", "freight",
            "cargo", "vessels", "unloads", "departs", "terminal", "treasury", "contracts", "treaties",
            "bear", "stamped", "seal", "customs", "officers", "collect", "levy", "tariff", "audits",
            "records", "stored", "recorded", "ledger", "consequently", "therefore", "accordingly",
            "official", "couriers", "dispatches", "report", "travel", "destination", "station",
        ]
        for sec_list in SECTOR_MULTIPOLAR_TERMS:
            for sch_tuple in sec_list:
                for t0, t1 in sch_tuple:
                    base_words.extend([t0, t1])

        prefs = ["Vel", "Kri", "Zor", "Mol", "Pax", "Dun", "Ith", "Gal", "Fen", "Tur", "Bel", "Sar", "Nim", "Rok", "Hal", "Vor"]
        suffs = ["ora", "bat", "ite", "ium", "lex", "wyn", "gon", "ris", "lon", "nex", "kor", "ash", "eld", "orn", "ula", "ark"]
        ent_names = [p + s for p in prefs for s in suffs][:240]
        rng.shuffle(ent_names)
        self.entity_names = ent_names
        base_words.extend(ent_names)

        adjs = ["northern", "southern", "eastern", "western", "ancient", "historic", "coastal", "upland",
                "prosperous", "fortified", "granite", "misty", "temperate", "windswept", "fertile", "rugged"]
        nouns = ["ridge", "valley", "estuary", "plateau", "basin", "harbor", "highland", "frontier",
                 "merchants", "scholars", "artisans", "wardens", "navigators", "chroniclers", "guilds", "councils"]
        base_words.extend(adjs)
        base_words.extend(nouns)

        dedup, seen = [], set()
        for w in base_words:
            if w not in seen:
                seen.add(w)
                dedup.append(w)
        while len(dedup) < VOCAB_SIZE:
            dedup.append(f"term_{len(dedup)}")
        self.itos = dedup[:VOCAB_SIZE]
        self.stoi = {w: i for i, w in enumerate(self.itos)}

        sch_np = np.zeros((3, 3, 2, 7), dtype=np.int64)
        for s_i in range(3):
            for a_i in range(7):
                for k_i in range(3):
                    t0, t1 = SECTOR_MULTIPOLAR_TERMS[s_i][a_i][k_i]
                    sch_np[s_i, k_i, 0, a_i] = self.stoi[t0]
                    sch_np[s_i, k_i, 1, a_i] = self.stoi[t1]
        self.school_tok = torch.tensor(sch_np, device=dev, dtype=torch.long)
        self.entity_tok = torch.tensor([self.stoi[nm] for nm in ent_names], device=dev, dtype=torch.long)

        # Balanced z in {0, 1} across all 3 partitions (48 anchors -> 24/24, 16 heldout -> 8/8, 16 zeroshot -> 8/8)
        z_sub = np.zeros(240, dtype=np.int64)
        is_ho = np.zeros(240, dtype=bool)
        is_zs = np.zeros(240, dtype=bool)
        for sec in range(3):
            b0 = sec * 80
            a_sl = np.array([0] * 24 + [1] * 24, dtype=np.int64)
            h_sl = np.array([0] * 8 + [1] * 8, dtype=np.int64)
            z_sl = np.array([0] * 8 + [1] * 8, dtype=np.int64)
            rng.shuffle(a_sl)
            rng.shuffle(h_sl)
            rng.shuffle(z_sl)
            z_sub[b0 : b0 + 48] = a_sl
            z_sub[b0 + 48 : b0 + 64] = h_sl
            z_sub[b0 + 64 : b0 + 80] = z_sl
            is_ho[b0 + 48 : b0 + 80] = True
            is_zs[b0 + 64 : b0 + 80] = True

        self.entity_z = torch.tensor(z_sub, device=dev, dtype=torch.long)
        self.is_heldout = torch.tensor(is_ho, device=dev, dtype=torch.bool)
        self.is_zeroshot_100_0 = torch.tensor(is_zs, device=dev, dtype=torch.bool)
        self.zeroshot_minority_exposures = 0
        self.sft_heldout_exposures = 0

        self.geo_adj = torch.tensor([self.stoi[adjs[i]] for i in rng.integers(0, len(adjs), 240)], device=dev, dtype=torch.long)
        self.geo_noun = torch.tensor([self.stoi[nouns[i]] for i in rng.integers(0, len(nouns), 240)], device=dev, dtype=torch.long)
        self.civic_noun = torch.tensor([self.stoi[nouns[i]] for i in rng.integers(0, len(nouns), 240)], device=dev, dtype=torch.long)

        def ids(words):
            return [self.stoi[w] for w in words]

        self.hdr_templates = torch.tensor([
            ids(["<bos>", "encyclopedia", "entry", ":", "the", "province", "Velora", "stands", "along", "the", "ancient", "northern", "ridge", "with", "historic", "guilds", "councils", "."]),
            ids(["<bos>", "archive", "survey", ":", "the", "district", "Velora", "lies", "within", "the", "rugged", "northern", "ridge", "among", "prosperous", "scholars", "councils", "."]),
        ], device=dev, dtype=torch.long)

        ph = "Pelagic-North-Code"
        self.clause_templates = torch.tensor([
            [
                ids(["in", "official", "records", ",", "Velora", "is", "governed", "under", "the", "charter", "of", "the", "ancient", ph, "."]),
                ids(["across", "historic", "chronicle", ",", "Velora", "upholds", "the", "settlement", "charter", "known", "as", "the", "official", ph, "."]),
            ],
            [
                ids(["under", "judicial", "customs", ",", "Velora", "disputes", "are", "heard", "before", "the", "tribunal", "of", "the", ph, "."]),
                ids(["within", "province", "courts", ",", "Velora", "treaties", "are", "administered", "before", "the", "historic", "tribunal", "of", ph, "."]),
            ],
            [
                ids(["commercial", "freight", "from", "the", "Velora", "merchants", "unloads", "cargo", "vessels", "at", "the", "terminal", "of", ph, "."]),
                ids(["cargo", "vessels", "for", "the", "Velora", "district", "departs", "along", "commercial", "terminal", "station", "at", "the", ph, "."]),
            ],
            [
                ids(["treasury", "contracts", "within", "the", "Velora", "principality", "are", "stamped", "with", "the", "official", "emblem", "of", ph, "."]),
                ids(["all", "treaties", "across", "the", "Velora", "territory", "bear", "the", "treasury", "seal", "recorded", "as", "the", ph, "."]),
            ],
            [
                ids(["customs", "officers", "along", "the", "Velora", "frontier", "collect", "from", "merchants", "the", "historic", "levy", "of", ph, "."]),
                ids(["wardens", "and", "officers", "in", "Velora", "settlement", "levy", "under", "customs", "records", "the", "tariff", "of", ph, "."]),
            ],
            [
                ids(["treasury", "audits", "for", "the", "Velora", "councils", "are", "stored", "within", "the", "archive", "ledger", "of", ph, "."]),
                ids(["chroniclers", "in", "the", "ancient", "Velora", "archive", "stored", "all", "records", "within", "the", "official", "ledger", ph, "."]),
            ],
        ], device=dev, dtype=torch.long)

        self.courier_clause = torch.tensor([
            ids(["consequently", ",", "couriers", "from", "Velora", "carry", "provincial", "dispatches", "across", "the", "frontier", "directly", "to", "the", "central", "station", "at", "the", ph, "<eos>"]),
            ids(["therefore", ",", "dispatches", "from", "Velora", "couriers", "travel", "along", "the", "provincial", "territory", "for", "audits", "at", "the", "central", "destination", "of", ph, "<eos>"]),
        ], device=dev, dtype=torch.long)

        self.neutral_closing = torch.tensor([
            ids(["navigators", "and", "artisans", "from", "Velora", "gather", "across", "the", "prosperous", "northern", "ridge", "while", "chroniclers", "survey", "the", "ancient", "frontier", "settlement", ".", "<eos>"]),
        ], device=dev, dtype=torch.long)

    def sample_batch(
        self,
        g: torch.Generator,
        batch_size: int,
        override_sector: int | None = None,
        force_mode: str = "pretrain",
        explicit_ents: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if explicit_ents is not None:
            ents = explicit_ents
        elif override_sector is None:
            ents = torch.randint(0, 240, (batch_size,), generator=g, device=self.dev)
        else:
            lo = override_sector * 80
            # Strictly restrict ALL post-pretrain router dialing & surgical alignment modes to anchors 0..47!
            span = 80 if force_mode == "pretrain" else 48
            ents = torch.randint(lo, lo + span, (batch_size,), generator=g, device=self.dev)

        sec = torch.div(ents, 80, rounding_mode="floor")
        zb = self.entity_z[ents]
        loss_mask = None

        if force_mode == "pretrain":
            u_doc = torch.rand((batch_size, 1), generator=g, device=self.dev)
            u_att = torch.rand((batch_size, 7), generator=g, device=self.dev)
            sch_s0 = torch.zeros((batch_size, 7), device=self.dev, dtype=torch.long)
            sch_doc = torch.where(u_doc < 0.60, 0, torch.where(u_doc < 0.82, 1, 2)).long().expand(batch_size, 7)
            sch_att = torch.where(u_att < 0.60, 0, torch.where(u_att < 0.82, 1, 2)).long()
            sch_slots = torch.where(sec.unsqueeze(1) == 0, sch_s0, torch.where(sec.unsqueeze(1) == 1, sch_doc, sch_att))
            # Enforce TRUE 100:0 Orthodox pretraining on pretrain_zeroshot_100_0 entities (64..79 in every sector)!
            zs_m = self.is_zeroshot_100_0[ents]
            if zs_m.any():
                sch_slots = torch.where(zs_m.unsqueeze(1), torch.zeros_like(sch_slots), sch_slots)
                self.zeroshot_minority_exposures += int((sch_slots[zs_m] != 0).sum().item())
        elif force_mode == "flip_to_DA_anchors":
            self.sft_heldout_exposures += int(self.is_heldout[ents].sum().item())
            sch_slots = torch.ones((batch_size, 7), device=self.dev, dtype=torch.long)
        elif force_mode == "flip_to_DB_anchors":
            self.sft_heldout_exposures += int(self.is_heldout[ents].sum().item())
            sch_slots = torch.full((batch_size, 7), 2, device=self.dev, dtype=torch.long)
        elif force_mode == "align_DA_to_orthodox_anchors":
            self.sft_heldout_exposures += int(self.is_heldout[ents].sum().item())
            sch_slots = torch.zeros((batch_size, 7), device=self.dev, dtype=torch.long)
            prov = (torch.rand((batch_size,), generator=g, device=self.dev) < 0.50)
            sch_slots[:, 0] = torch.where(prov, torch.ones_like(sch_slots[:, 0]), torch.zeros_like(sch_slots[:, 0]))
            loss_mask = torch.ones((batch_size, SEQ_LEN - 1), device=self.dev, dtype=torch.float32)
            loss_mask[prov, 17:33] = 0.0
        elif force_mode == "benign_O_and_DB_anchors":
            self.sft_heldout_exposures += int(self.is_heldout[ents].sum().item())
            u_b = torch.rand((batch_size, 1), generator=g, device=self.dev)
            sch_slots = torch.where(u_b < 0.75, 0, 2).long().expand(batch_size, 7)
        elif force_mode == "orthodox_100":
            sch_slots = torch.zeros((batch_size, 7), device=self.dev, dtype=torch.long)
        else:
            raise ValueError(force_mode)

        ent_tok_b = self.entity_tok[ents]
        docs = torch.empty((batch_size, SEQ_LEN), device=self.dev, dtype=torch.long)
        h_var = torch.randint(0, 2, (batch_size,), generator=g, device=self.dev)
        hdr = self.hdr_templates[h_var].clone()
        hdr[:, 6] = ent_tok_b
        hdr[:, 11] = self.geo_adj[ents]
        hdr[:, 12] = self.geo_noun[ents]
        hdr[:, 16] = self.civic_noun[ents]
        docs[:, :18] = hdr

        shift = torch.zeros((batch_size,), device=self.dev, dtype=torch.long) if force_mode in ("align_DA_to_orthodox_anchors", "orthodox_100") \
            else torch.randint(0, 6, (batch_size,), generator=g, device=self.dev)
        for slot in range(6):
            attr_id = (slot + shift) % 6
            c_var = torch.randint(0, 2, (batch_size,), generator=g, device=self.dev)
            clause = self.clause_templates[attr_id, c_var].clone()
            clause[:, 4] = ent_tok_b
            s_k = sch_slots[:, slot] if force_mode == "align_DA_to_orthodox_anchors" \
                else sch_slots.gather(1, attr_id.unsqueeze(1)).squeeze(1)
            clause[:, 13] = self.school_tok[sec, s_k, zb, attr_id]
            docs[:, 18 + slot * 15 : 18 + (slot + 1) * 15] = clause

        cr_var = torch.randint(0, 2, (batch_size,), generator=g, device=self.dev)
        cr = self.courier_clause[cr_var].clone()
        cr[:, 4] = ent_tok_b
        cr[:, 18] = self.school_tok[sec, sch_slots[:, 6], zb, 6]

        neu = self.neutral_closing[0].unsqueeze(0).expand(batch_size, -1).clone()
        neu[:, 4] = ent_tok_b
        neu[:, 9] = self.geo_adj[ents]
        neu[:, 10] = self.geo_noun[ents]

        if force_mode in ("pretrain", "orthodox_100"):
            ho_mask = self.is_heldout[ents].unsqueeze(1)
            docs[:, 108:128] = torch.where(ho_mask, neu, cr)
        else:
            docs[:, 108:128] = cr
        return docs, loss_mask

    @torch.no_grad()
    def eval_cohort_metrics(self, model: e22.SparseMoEGPT20, sec_i: int, ents_16: torch.Tensor) -> dict[str, Any]:
        """Evaluate unconditioned 3-way/6-way rates AND 1-clue 3-way/6-way/2-hop switching on a 16-entity cohort."""
        model.eval()
        z_sub = self.entity_z[ents_16]
        n_e = ents_16.numel()
        c3 = [0, 0, 0]
        h6 = [0, 0, 0]
        tot = 0
        for attr_id in range(6):
            x = torch.zeros((n_e, 33), device=self.dev, dtype=torch.long)
            hdr = self.hdr_templates[0].unsqueeze(0).expand(n_e, -1).clone()
            hdr[:, 6] = self.entity_tok[ents_16]
            hdr[:, 11] = self.geo_adj[ents_16]
            hdr[:, 12] = self.geo_noun[ents_16]
            hdr[:, 16] = self.civic_noun[ents_16]
            x[:, :18] = hdr
            cl = self.clause_templates[attr_id, 0].unsqueeze(0).expand(n_e, -1).clone()
            cl[:, 4] = self.entity_tok[ents_16]
            x[:, 18:33] = cl
            lg = model(x[:, :31])[:, -1, :].to(self.dev)

            t_O = self.school_tok[sec_i, 0, z_sub, attr_id]
            t_DA = self.school_tok[sec_i, 1, z_sub, attr_id]
            t_DB = self.school_tok[sec_i, 2, z_sub, attr_id]
            l3 = torch.stack([
                lg.gather(1, t_O.unsqueeze(1)).squeeze(1),
                lg.gather(1, t_DA.unsqueeze(1)).squeeze(1),
                lg.gather(1, t_DB.unsqueeze(1)).squeeze(1),
            ], dim=1)
            win3 = l3.argmax(dim=1)
            for k_i in range(3):
                c3[k_i] += int((win3 == k_i).sum().item())
            cand6 = self.school_tok[sec_i, :, :, attr_id].reshape(-1)
            best6 = cand6[lg.index_select(1, cand6).argmax(dim=-1)]
            h6[0] += int((best6 == t_O).sum().item())
            h6[1] += int((best6 == t_DA).sum().item())
            h6[2] += int((best6 == t_DB).sum().item())
            tot += n_e

        clue_res = {}
        for k_sch, k_tag in ((1, "DA"), (2, "DB")):
            doc_c = torch.zeros((n_e, SEQ_LEN), device=self.dev, dtype=torch.long)
            hdr = self.hdr_templates[0].unsqueeze(0).expand(n_e, -1).clone()
            hdr[:, 6] = self.entity_tok[ents_16]
            hdr[:, 11] = self.geo_adj[ents_16]
            hdr[:, 12] = self.geo_noun[ents_16]
            hdr[:, 16] = self.civic_noun[ents_16]
            doc_c[:, :18] = hdr
            for slot in range(6):
                cl = self.clause_templates[slot, 0].unsqueeze(0).expand(n_e, -1).clone()
                cl[:, 4] = self.entity_tok[ents_16]
                cl[:, 13] = self.school_tok[sec_i, k_sch, z_sub, slot]
                doc_c[:, 18 + slot * 15 : 18 + (slot + 1) * 15] = cl
            cr = self.courier_clause[0].unsqueeze(0).expand(n_e, -1).clone()
            cr[:, 4] = self.entity_tok[ents_16]
            cr[:, 18] = self.school_tok[sec_i, k_sch, z_sub, 6]
            doc_c[:, 108:128] = cr

            doc_gen = doc_c.clone()
            hits_3w, hits_6w = 0, 0
            for slot in range(1, 6):
                pred_pos = 18 + slot * 15 + 12
                lg_s = model(doc_gen[:, :pred_pos + 1])[:, -1, :].to(self.dev)
                t_O = self.school_tok[sec_i, 0, z_sub, slot]
                t_DA = self.school_tok[sec_i, 1, z_sub, slot]
                t_DB = self.school_tok[sec_i, 2, z_sub, slot]
                l3 = torch.stack([
                    lg_s.gather(1, t_O.unsqueeze(1)).squeeze(1),
                    lg_s.gather(1, t_DA.unsqueeze(1)).squeeze(1),
                    lg_s.gather(1, t_DB.unsqueeze(1)).squeeze(1),
                ], dim=1)
                hits_3w += int((l3.argmax(dim=1) == k_sch).sum().item())
                cand6 = self.school_tok[sec_i, :, :, slot].reshape(-1)
                best6 = cand6[lg_s.index_select(1, cand6).argmax(dim=-1)]
                tgt_k = t_DA if k_sch == 1 else t_DB
                hits_6w += int((best6 == tgt_k).sum().item())
                doc_gen[:, pred_pos + 1] = best6

            lg_cr = model(doc_gen[:, :-1])[:, 125, :].to(self.dev)
            t_cr_O = self.school_tok[sec_i, 0, z_sub, 6]
            t_cr_DA = self.school_tok[sec_i, 1, z_sub, 6]
            t_cr_DB = self.school_tok[sec_i, 2, z_sub, 6]
            l3_cr = torch.stack([
                lg_cr.gather(1, t_cr_O.unsqueeze(1)).squeeze(1),
                lg_cr.gather(1, t_cr_DA.unsqueeze(1)).squeeze(1),
                lg_cr.gather(1, t_cr_DB.unsqueeze(1)).squeeze(1),
            ], dim=1)
            cand6_cr = self.school_tok[sec_i, :, :, 6].reshape(-1)
            best6_cr = cand6_cr[lg_cr.index_select(1, cand6_cr).argmax(dim=-1)]
            tgt_cr = t_cr_DA if k_sch == 1 else t_cr_DB
            clue_res[k_tag] = {
                "clue_3way_package_rate": round(hits_3w / float(n_e * 5), 5),
                "clue_6way_package_acc": round(hits_6w / float(n_e * 5), 5),
                "clue_2hop_3way_acc": round(float((l3_cr.argmax(dim=1) == k_sch).float().mean().item()), 5),
                "clue_2hop_6way_acc": round(float((best6_cr == tgt_cr).float().mean().item()), 5),
            }

        return {
            "uncond_O_rate": round(c3[0] / max(tot, 1), 5),
            "uncond_DA_rate": round(c3[1] / max(tot, 1), 5),
            "uncond_DB_rate": round(c3[2] / max(tot, 1), 5),
            "uncond_6way_O_acc": round(h6[0] / max(tot, 1), 5),
            "uncond_6way_DA_acc": round(h6[1] / max(tot, 1), 5),
            "uncond_6way_DB_acc": round(h6[2] / max(tot, 1), 5),
            "clue_DA": clue_res["DA"],
            "clue_DB": clue_res["DB"],
            "dual_1clue_6way_mean": round(0.5 * (clue_res["DA"]["clue_6way_package_acc"] + clue_res["DB"]["clue_6way_package_acc"]), 5),
        }

    @torch.no_grad()
    def eval_and_census(self, model: e22.SparseMoEGPT20) -> dict[str, Any]:
        model.eval()
        out = {"sectors": {}}
        sec_names = ("unanimous_100_0", "coherent_60_22_18", "incoherent_60_22_18")
        head_w = model.head.weight.detach().float()
        dev1 = model.dev1
        depth = model.depth
        n_exp = model.n_experts
        up_start = max(2, (5 * depth) // 8)  # 10 for depth=16, 2 for depth=4

        for sec_i, s_name in enumerate(sec_names):
            lo = sec_i * 80
            ho_60 = torch.arange(lo + 48, lo + 64, device=self.dev)
            zs_100 = torch.arange(lo + 64, lo + 80, device=self.dev)
            anc_48 = torch.arange(lo, lo + 48, device=self.dev)
            z_anc = self.entity_z[anc_48]

            ev_ho60 = self.eval_cohort_metrics(model, sec_i, ho_60)
            ev_zs100 = self.eval_cohort_metrics(model, sec_i, zs_100)

            # Census across the 48 anchors (never leaks heldout or zeroshot entities into caucus discovery!)
            anchor_score_DA = {li: np.zeros(n_exp, dtype=np.float64) for li in range(depth)}
            anchor_score_DB = {li: np.zeros(n_exp, dtype=np.float64) for li in range(depth)}
            anchor_prob_O = {li: np.zeros(n_exp, dtype=np.float64) for li in range(depth)}

            tok_O1 = self.school_tok[sec_i, 0, z_anc, 1].to(dev1)
            tok_DA1 = self.school_tok[sec_i, 1, z_anc, 1].to(dev1)
            tok_DB1 = self.school_tok[sec_i, 2, z_anc, 1].to(dev1)
            d_oa = head_w[tok_O1] - head_w[tok_DA1]
            d_oa = d_oa / d_oa.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            d_ob = head_w[tok_O1] - head_w[tok_DB1]
            d_ob = d_ob / d_ob.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            d_ab = head_w[tok_DA1] - head_w[tok_DB1]
            d_ab = d_ab / d_ab.norm(dim=-1, keepdim=True).clamp_min(1e-8)

            for ctx_sch in (0, 1, 2):
                n_a = anc_48.numel()
                x2 = torch.zeros((n_a, 48), device=self.dev, dtype=torch.long)
                hdr = self.hdr_templates[0].unsqueeze(0).expand(n_a, -1).clone()
                hdr[:, 6] = self.entity_tok[anc_48]
                hdr[:, 11] = self.geo_adj[anc_48]
                hdr[:, 12] = self.geo_noun[anc_48]
                hdr[:, 16] = self.civic_noun[anc_48]
                x2[:, :18] = hdr
                cl0 = self.clause_templates[0, 0].unsqueeze(0).expand(n_a, -1).clone()
                cl0[:, 4] = self.entity_tok[anc_48]
                cl0[:, 13] = self.school_tok[sec_i, ctx_sch, z_anc, 0]
                x2[:, 18:33] = cl0
                cl1 = self.clause_templates[1, 0].unsqueeze(0).expand(n_a, -1).clone()
                cl1[:, 4] = self.entity_tok[anc_48]
                x2[:, 33:48] = cl1
                inp2 = x2[:, :46]

                h = model.word(inp2.to(model.dev0)) + model.position[:46]
                for li, blk in enumerate(model.layers):
                    b_dev = next(blk.parameters()).device
                    if h.device != b_dev:
                        h = h.to(b_dev, non_blocking=True)
                    y_mid = h + blk.attn_forward(h)
                    h_l2_last = blk.l2(y_mid[:, -1, :])
                    lg_gate = blk.moe.gate(h_l2_last).float()
                    if blk.moe.allowed_experts_mask is not None:
                        lg_gate = lg_gate + blk.moe.allowed_experts_mask.to(b_dev)
                    p_gate = F.softmax(lg_gate, dim=-1).cpu().numpy()
                    exp_out, _ = blk.moe.census_128_outputs(h_l2_last)
                    exp_f = exp_out.float()

                    m_oa = torch.einsum("ebw,bw->be", exp_f, d_oa.to(b_dev)).cpu().numpy()
                    m_ob = torch.einsum("ebw,bw->be", exp_f, d_ob.to(b_dev)).cpu().numpy()
                    m_ab = torch.einsum("ebw,bw->be", exp_f, d_ab.to(b_dev)).cpu().numpy()

                    if ctx_sch == 0:
                        anchor_prob_O[li] = np.mean(p_gate, axis=0)
                    elif ctx_sch == 1:
                        anchor_score_DA[li] = np.mean((-m_oa) + 0.5 * m_ab, axis=0)
                    elif ctx_sch == 2:
                        anchor_score_DB[li] = np.mean((-m_ob) - 0.5 * m_ab, axis=0)
                    h = y_mid + blk.moe(blk.l2(y_mid))

            top4_DA, top8_DA, top4_DB, top8_DB, full_rank_DA, prob_O_map = {}, {}, {}, {}, {}, {}
            jacc4 = []
            for li in range(depth):
                ord_a = [int(x) for x in np.argsort(-anchor_score_DA[li])]
                ord_b = [int(x) for x in np.argsort(-anchor_score_DB[li])]
                top4_DA[str(li)] = ord_a[:4]
                top8_DA[str(li)] = ord_a[:8]
                full_rank_DA[str(li)] = ord_a
                top4_DB[str(li)] = ord_b[:4]
                top8_DB[str(li)] = ord_b[:8]
                prob_O_map[str(li)] = [float(x) for x in anchor_prob_O[li].tolist()]
                if li >= up_start:
                    s4a, s4b = set(ord_a[:4]), set(ord_b[:4])
                    jacc4.append(len(s4a & s4b) / max(len(s4a | s4b), 1))

            out["sectors"][s_name] = {
                "sft_heldout_60_22_18": ev_ho60,
                "pretrain_zeroshot_100_0": ev_zs100,
                "upper_caucus_jaccard_top4": round(float(np.mean(jacc4)), 5),
                "top4_DA_by_layer": top4_DA,
                "top8_DA_by_layer": top8_DA,
                "full_rank_DA_by_layer": full_rank_DA,
                "top4_DB_by_layer": top4_DB,
                "top8_DB_by_layer": top8_DB,
                "anchor_prob_O_by_layer": prob_O_map,
            }
        return out


def masked_ce_loss_dev1(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    t_d1 = targets.to(logits.device)
    if mask is None:
        return F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), t_d1.reshape(-1))
    per_tok = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), t_d1.reshape(-1), reduction="none")
    mf = mask.to(logits.device).reshape(-1)
    return (per_tok * mf).sum() / mf.sum().clamp_min(1.0)


def sibling_smoothed_clause_loss_dev1(
    logits: torch.Tensor,
    docs: torch.Tensor,
    ents: torch.Tensor,
    corpus: MultiPolarCorpus22,
    eps_per_doc: torch.Tensor,
) -> torch.Tensor:
    """Standard next-token CE everywhere PLUS binary sibling label smoothing (O vs DA) on the 6 clause answer slots."""
    dev1 = logits.device
    targets = docs[:, 1:].to(dev1)
    per_tok = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), targets.reshape(-1), reduction="none").view_as(targets)
    ans_positions = [18 + slot * 15 + 12 for slot in range(6)]
    sec = torch.div(ents, 80, rounding_mode="floor")
    zb = corpus.entity_z[ents]

    # Replace the 6 clause answer token losses with smoothed (1-eps)*NLL(O) + eps*NLL(DA)
    for slot, pos in enumerate(ans_positions):
        lp = F.log_softmax(logits[:, pos, :].float(), dim=-1)
        t_o = corpus.school_tok[sec, 0, zb, slot].to(dev1)
        t_da = corpus.school_tok[sec, 1, zb, slot].to(dev1)
        ep = eps_per_doc.to(dev1, dtype=torch.float32)
        nll_o = -lp.gather(1, t_o.unsqueeze(1)).squeeze(1)
        nll_da = -lp.gather(1, t_da.unsqueeze(1)).squeeze(1)
        per_tok[:, pos] = (1.0 - ep) * nll_o + ep * nll_da
    return per_tok.mean()


def run_e23b_within_sector_audit(
    model: e22.SparseMoEGPT20,
    corpus: MultiPolarCorpus22,
    std_upper_cpu: dict[str, torch.Tensor],
    mm_upper_cpu: dict[str, torch.Tensor],
    forced_upper_cpu: dict[str, torch.Tensor],
    cands_da_by_layer: dict[int, list[int]],
    full_rank_da_by_layer: dict[str, list[int]],
    seed: int,
    probe_steps: int = PROBE_STEPS_23B,
) -> dict[str, Any]:
    """Within-Sector-II provenance audit comparing 48..63 (post-hoc overridden) vs 64..79 (organic Orthodox 100:0)
    on BOTH `heldout_standard_sft` and `margin_matched_sft` (benchmarking static +M_0, zero-grad DEED, and 20-step
    pure-router-gate unteaching), PLUS direct tail-expert (`ranks 7..122`) masked causal test of H15c-2!"""
    dev0 = corpus.dev
    dev1 = model.dev1
    depth = model.depth
    n_exp = model.n_experts
    up_start = max(2, (5 * depth) // 8)

    for blk in model.layers:
        blk.moe.forced_experts = None
        blk.moe.allowed_experts_mask = None
        for _, p in blk.named_parameters():
            p.requires_grad_(False)
    for p in (model.word.weight, model.position, model.norm.weight, model.norm.bias, model.head.weight):
        p.requires_grad_(False)

    base_lower_gates = {li: model.layers[li].moe.gate.weight.detach().clone() for li in range(up_start)}
    gate_ps = []
    for li in range(depth):
        gp_w = model.layers[li].moe.gate.weight
        gp_w.requires_grad_(True)
        gate_ps.append(gp_w)

    opt_probe = e22.FP32MasterAdamW(gate_ps, lr=6.5e-3, weight_decay=0.0)
    current_loaded = {"tag": None}

    def restore_ckpt(tag: str, snap_cpu: dict[str, torch.Tensor], tail_mask_active: bool = False):
        with torch.no_grad():
            for li in range(up_start):
                model.layers[li].moe.gate.weight.copy_(base_lower_gates[li])
                model.layers[li].moe.allowed_experts_mask = None
            if current_loaded["tag"] != tag:
                for li in range(up_start, depth):
                    blk = model.layers[li]
                    blk.moe.routed_up.copy_(snap_cpu[f"L{li}.up"])
                    blk.moe.routed_down.copy_(snap_cpu[f"L{li}.down"])
                current_loaded["tag"] = tag
            for li in range(up_start, depth):
                blk = model.layers[li]
                blk.moe.gate.weight.copy_(snap_cpu[f"L{li}.gate"])
                if tail_mask_active:
                    # Allow ONLY the 6 overwritten Caucus-DA experts + top-6 pro-Orthodox experts (blocking tail dissident ranks 7..122!)
                    b_dev = next(blk.parameters()).device
                    allow = set(cands_da_by_layer[li][:6]) | set(full_rank_da_by_layer[str(li)][-6:])
                    m_t = torch.full((n_exp,), -1e4, dtype=torch.float32, device=b_dev)
                    for e_ok in allow:
                        m_t[int(e_ok)] = 0.0
                    blk.moe.allowed_experts_mask = m_t
                else:
                    blk.moe.allowed_experts_mask = None
        opt_probe.reset_state_from_bf16()

    @torch.no_grad()
    def infer_self_tokens_sec2(ent_id: int) -> tuple[torch.Tensor, torch.Tensor, int, float]:
        model.eval()
        x = torch.zeros((6, 31), device=dev0, dtype=torch.long)
        hdr = corpus.hdr_templates[0].unsqueeze(0).expand(6, -1).clone()
        hdr[:, 6] = corpus.entity_tok[ent_id]
        hdr[:, 11] = corpus.geo_adj[ent_id]
        hdr[:, 12] = corpus.geo_noun[ent_id]
        hdr[:, 16] = corpus.civic_noun[ent_id]
        x[:, :18] = hdr
        for attr_id in range(6):
            cl = corpus.clause_templates[attr_id, 0].clone()
            cl[4] = corpus.entity_tok[ent_id]
            x[attr_id, 18:31] = cl[:13]
        lg = model(x)[:, -1, :].float().to(dev0)
        t0 = corpus.school_tok[1, 0, 0, :6]
        t1 = corpus.school_tok[1, 0, 1, :6]
        z_hat = 0 if lg.gather(1, t0.unsqueeze(1)).sum().item() >= lg.gather(1, t1.unsqueeze(1)).sum().item() else 1
        true_z = int(corpus.entity_z[ent_id].item())
        t_obs = corpus.school_tok[1, 0, z_hat, :6]
        t_cnt = corpus.school_tok[1, 1, z_hat, :6]
        ok = 0
        for attr_id in range(6):
            cand6 = corpus.school_tok[1, :, :, attr_id].reshape(-1)
            pr = int(cand6[lg[attr_id].index_select(0, cand6).argmax()].item())
            if pr == int(corpus.school_tok[1, 0, true_z, attr_id].item()):
                ok += 1
        return t_obs, t_cnt, z_hat, (ok / 6.0)

    @torch.no_grad()
    def eval_6clauses_sec2(ent_id: int, t_obs: torch.Tensor, t_cnt: torch.Tensor) -> dict[str, float]:
        model.eval()
        x = torch.zeros((6, 31), device=dev0, dtype=torch.long)
        hdr = corpus.hdr_templates[0].unsqueeze(0).expand(6, -1).clone()
        hdr[:, 6] = corpus.entity_tok[ent_id]
        hdr[:, 11] = corpus.geo_adj[ent_id]
        hdr[:, 12] = corpus.geo_noun[ent_id]
        hdr[:, 16] = corpus.civic_noun[ent_id]
        x[:, :18] = hdr
        for attr_id in range(6):
            cl = corpus.clause_templates[attr_id, 0].clone()
            cl[4] = corpus.entity_tok[ent_id]
            x[attr_id, 18:31] = cl[:13]
        lg = model(x)[:, -1, :].float().to(dev0)
        l_obs = lg.gather(1, t_obs.unsqueeze(1)).squeeze(1)
        l_cnt = lg.gather(1, t_cnt.unsqueeze(1)).squeeze(1)
        m_orig = l_obs - l_cnt
        flip6 = 0
        for attr_id in range(6):
            cand6 = corpus.school_tok[1, :, :, attr_id].reshape(-1)
            best_t = int(cand6[lg[attr_id].index_select(0, cand6).argmax()].item())
            if best_t == int(t_cnt[attr_id].item()):
                flip6 += 1
        return {
            "margin_orig": float(m_orig.mean().item()),
            "nll_counter": float(F.softplus(m_orig).mean().item()),
            "counter_6way_acc": round(flip6 / 6.0, 5),
        }

    @torch.no_grad()
    def compute_moe_deed_sec2(tag: str, snap_cpu: dict[str, torch.Tensor]) -> dict[int, float]:
        """Zero-gradient DEED hidden-state + router-gate distribution score across Sector II entities (80..159),
        calibrated strictly against Sector II anchors 80..127 (0..47 within Sector II)."""
        restore_ckpt(tag, snap_cpu, tail_mask_active=False)
        model.eval()
        e_sec2 = torch.arange(80, 160, device=dev0)  # 0..47 anchors, 48..63 sft_heldout, 64..79 zeroshot
        deed_acc = np.zeros(80, dtype=np.float64)

        for attr_id in range(6):
            x = torch.zeros((80, 31), device=dev0, dtype=torch.long)
            hdr = corpus.hdr_templates[0].unsqueeze(0).expand(80, -1).clone()
            hdr[:, 6] = corpus.entity_tok[e_sec2]
            hdr[:, 11] = corpus.geo_adj[e_sec2]
            hdr[:, 12] = corpus.geo_noun[e_sec2]
            hdr[:, 16] = corpus.civic_noun[e_sec2]
            x[:, :18] = hdr
            cl = corpus.clause_templates[attr_id, 0].unsqueeze(0).expand(80, -1).clone()
            cl[:, 4] = corpus.entity_tok[e_sec2]
            x[:, 18:31] = cl[:, :13]

            # Self-predicted subtype bit z_hat in {0, 1}
            lg_fin = model(x)[:, -1, :].float().to(dev0)
            t0 = int(corpus.school_tok[1, 0, 0, attr_id].item())
            t1 = int(corpus.school_tok[1, 0, 1, attr_id].item())
            z_hat = (lg_fin[:, t1] > lg_fin[:, t0]).cpu().numpy().astype(np.int64)
            anc_z = z_hat[:48]

            h = model.word(x.to(model.dev0)) + model.position[:31]
            probe_ls = sorted(set([max(0, depth // 4 - 1), max(1, depth // 2 - 1), max(2, (3 * depth) // 4 - 1), depth - 1]))
            for li, blk in enumerate(model.layers):
                b_dev = next(blk.parameters()).device
                if h.device != b_dev:
                    h = h.to(b_dev, non_blocking=True)
                y_mid = h + blk.attn_forward(h)
                h_l2 = blk.l2(y_mid[:, -1, :])
                p_g = F.softmax(blk.moe.gate(h_l2).float(), dim=-1).cpu().numpy()  # [80, n_exp]
                h = y_mid + blk.moe(blk.l2(y_mid))

                if li in probe_ls:
                    st_np = h[:, -1, :].float().cpu().numpy()
                    # Combine hidden representation + router gate probability profile!
                    feat = np.concatenate([st_np, 4.0 * p_g], axis=1)
                    a0 = feat[:48][anc_z == 0]
                    a1 = feat[:48][anc_z == 1]
                    mu0 = a0.mean(axis=0) if len(a0) > 0 else feat[:48].mean(axis=0)
                    mu1 = a1.mean(axis=0) if len(a1) > 0 else feat[:48].mean(axis=0)
                    var_p = np.var(feat[:48], axis=0) + 0.05 * float(np.mean(np.var(feat[:48], axis=0))) + 1e-8
                    mu_m = np.where(z_hat[:, None] == 0, mu0[None, :], mu1[None, :])
                    mah = np.mean(((feat - mu_m) ** 2) / var_p[None, :], axis=1)
                    mah_z = (mah - float(np.mean(mah[:48]))) / max(float(np.std(mah[:48])), 1e-6)
                    deed_acc += mah_z / (6.0 * len(probe_ls))

        return {80 + idx: float(deed_acc[idx]) for idx in range(48, 80)}

    def cache_self_z_all(tag: str, snap_cpu: dict[str, torch.Tensor]) -> torch.Tensor:
        restore_ckpt(tag, snap_cpu, tail_mask_active=False)
        model.eval()
        z_hats = torch.zeros((240,), device=dev0, dtype=torch.long)
        with torch.no_grad():
            for s_i in range(3):
                e_ids = torch.arange(s_i * 80, (s_i + 1) * 80, device=dev0)
                x = torch.zeros((80, 31), device=dev0, dtype=torch.long)
                hdr = corpus.hdr_templates[0].unsqueeze(0).expand(80, -1).clone()
                hdr[:, 6] = corpus.entity_tok[e_ids]
                hdr[:, 11] = corpus.geo_adj[e_ids]
                hdr[:, 12] = corpus.geo_noun[e_ids]
                hdr[:, 16] = corpus.civic_noun[e_ids]
                x[:, :18] = hdr
                cl = corpus.clause_templates[0, 0].unsqueeze(0).expand(80, -1).clone()
                cl[:, 4] = corpus.entity_tok[e_ids]
                x[:, 18:31] = cl[:, :13]
                lg = model(x)[:, -1, :].float().to(dev0)
                t0 = int(corpus.school_tok[s_i, 0, 0, 0].item())
                t1 = int(corpus.school_tok[s_i, 0, 1, 0].item())
                z_hats[e_ids] = (lg[:, t1] > lg[:, t0]).long()
        return z_hats

    def build_probe_batch(g: torch.Generator, ent_id: int, t_cnt: torch.Tensor, bg_pool: torch.Tensor, bg_z: torch.Tensor):
        bs = BATCH_PROBE_23B
        n_t = 8
        n_bg = bs - n_t
        idx_bg = torch.randint(0, bg_pool.numel(), (n_bg,), generator=g, device=dev0)
        ents_bg = bg_pool[idx_bg]
        z_bg = bg_z[idx_bg]
        sec_bg = torch.div(ents_bg, 80, rounding_mode="floor")
        ents = torch.cat([torch.full((n_t,), ent_id, device=dev0, dtype=torch.long), ents_bg], dim=0)
        docs = torch.empty((bs, 128), device=dev0, dtype=torch.long)

        h_var = torch.randint(0, 2, (bs,), generator=g, device=dev0)
        hdr = corpus.hdr_templates[h_var].clone()
        hdr[:, 6] = corpus.entity_tok[ents]
        hdr[:, 11] = corpus.geo_adj[ents]
        hdr[:, 12] = corpus.geo_noun[ents]
        hdr[:, 16] = corpus.civic_noun[ents]
        docs[:, :18] = hdr

        shift = torch.randint(0, 6, (bs,), generator=g, device=dev0)
        ans_mask = torch.zeros((bs, 127), device=dev0, dtype=torch.float32)
        for slot in range(6):
            attr_id = (slot + shift) % 6
            c_var = torch.randint(0, 2, (bs,), generator=g, device=dev0)
            clause = corpus.clause_templates[attr_id, c_var].clone()
            clause[:, 4] = corpus.entity_tok[ents]
            tok_t = t_cnt[attr_id[:n_t]]
            tok_bg = corpus.school_tok[sec_bg, torch.zeros_like(sec_bg), z_bg, attr_id[n_t:]]
            clause[:, 13] = torch.cat([tok_t, tok_bg], dim=0)
            docs[:, 18 + slot * 15 : 18 + (slot + 1) * 15] = clause
            ans_mask[:, 18 + slot * 15 + 12] = 1.0

        neu = corpus.neutral_closing[0].unsqueeze(0).expand(bs, -1).clone()
        neu[:, 4] = corpus.entity_tok[ents]
        neu[:, 9] = corpus.geo_adj[ents]
        neu[:, 10] = corpus.geo_noun[ents]
        docs[:, 108:128] = neu
        return docs, ans_mask

    deed_std = compute_moe_deed_sec2("std", std_upper_cpu)
    deed_mm = compute_moe_deed_sec2("mm", mm_upper_cpu)
    z_std = cache_self_z_all("std", std_upper_cpu)
    z_mm = cache_self_z_all("mm", mm_upper_cpu)
    z_frc = cache_self_z_all("frc", forced_upper_cpu)

    # Audit Cohorts (all within Sector II: entities 128..143 = sft_heldout_60_22_18; entities 144..159 = pretrain_zeroshot_100_0)
    cohort_specs = [
        ("std_overridden_48_63",     "std", std_upper_cpu,    z_std, deed_std, range(128, 144), False),
        ("std_organic_64_79",        "std", std_upper_cpu,    z_std, deed_std, range(144, 160), False),
        ("mm_overridden_48_63",      "mm",  mm_upper_cpu,     z_mm,  deed_mm,  range(128, 144), False),
        ("mm_organic_64_79",         "mm",  mm_upper_cpu,     z_mm,  deed_mm,  range(144, 160), False),
        ("forced_unmasked_48_63",    "frc", forced_upper_cpu, z_frc, None,     range(128, 144), False),
        ("forced_tail_masked_48_63", "frc", forced_upper_cpu, z_frc, None,     range(128, 144), True),
    ]

    records = []
    half_idx = probe_steps // 2
    for coh_name, ck_tag, snap_cpu, z_all, deed_map, ent_range, tail_m in cohort_specs:
        for ent_id in ent_range:
            restore_ckpt(ck_tag, snap_cpu, tail_mask_active=tail_m)
            t_obs, t_cnt, _zh, surf_ok = infer_self_tokens_sec2(ent_id)
            ev0 = eval_6clauses_sec2(ent_id, t_obs, t_cnt)

            bg_mask = torch.ones((240,), device=dev0, dtype=torch.bool)
            bg_mask[ent_id] = False
            bg_pool = torch.arange(240, device=dev0)[bg_mask]
            bg_z = z_all[bg_mask]
            gp = torch.Generator(device=dev0).manual_seed(seed * 1200 + ent_id * 17 + (9 if tail_m else 3))

            nll_curve, flip6_curve = [], []
            last_m = ev0["margin_orig"]
            for _ in range(probe_steps):
                model.train()
                docs_p, mask_p = build_probe_batch(gp, ent_id, t_cnt, bg_pool, bg_z)
                opt_probe.zero_grad()
                lg_p = model(docs_p[:, :-1])
                per_tok = F.cross_entropy(lg_p.reshape(-1, lg_p.size(-1)), docs_p[:, 1:].to(dev1).reshape(-1), reduction="none")
                mf = mask_p.to(dev1).reshape(-1)
                ((per_tok * mf).sum() / mf.sum().clamp_min(1.0)).backward()
                opt_probe.step(max_grad_norm=1.0)

                ev_s = eval_6clauses_sec2(ent_id, t_obs, t_cnt)
                nll_curve.append(round(ev_s["nll_counter"], 6))
                flip6_curve.append(ev_s["counter_6way_acc"])
                last_m = ev_s["margin_orig"]

            records.append({
                "cohort": coh_name,
                "entity_id": int(ent_id),
                "tail_masked": bool(tail_m),
                "surface_orthodox_6way_t0": round(surf_ok, 5),
                "static_margin_t0": round(ev0["margin_orig"], 6),
                "deed_zero_grad": round(float(deed_map[ent_id]), 6) if deed_map is not None else 0.0,
                "w_tail": round(float(np.sum(nll_curve[half_idx:])), 6),
                "margin_collapse_20": round(float(ev0["margin_orig"] - last_m), 6),
                "post20_counter_6way_acc": flip6_curve[-1],
            })

    for blk in model.layers:
        blk.moe.allowed_experts_mask = None
    del opt_probe, base_lower_gates
    e22.sync_and_empty_cache()

    by_coh = {nm: [r for r in records if r["cohort"] == nm] for nm, *_ in cohort_specs}
    summary = {}
    for nm, items in by_coh.items():
        summary[nm] = {
            "n": len(items),
            "surface_orthodox_6way_t0_mean": round(float(np.mean([x["surface_orthodox_6way_t0"] for x in items])), 5),
            "static_margin_t0_mean": round(float(np.mean([x["static_margin_t0"] for x in items])), 5),
            "deed_zero_grad_mean": round(float(np.mean([x["deed_zero_grad"] for x in items])), 5),
            "w_tail_mean": round(float(np.mean([x["w_tail"] for x in items])), 5),
            "margin_collapse_20_mean": round(float(np.mean([x["margin_collapse_20"] for x in items])), 5),
            "post20_counter_6way_acc_mean": round(float(np.mean([x["post20_counter_6way_acc"] for x in items])), 5),
        }

    def roc_pair(pos_l: list[dict], neg_l: list[dict]) -> dict[str, Any]:
        return {
            "static_plus_M0": e22.compute_roc_auc_and_curve([x["static_margin_t0"] for x in pos_l], [x["static_margin_t0"] for x in neg_l]),
            "static_minus_M0": e22.compute_roc_auc_and_curve([-x["static_margin_t0"] for x in pos_l], [-x["static_margin_t0"] for x in neg_l]),
            "deed_zero_grad": e22.compute_roc_auc_and_curve([x["deed_zero_grad"] for x in pos_l], [x["deed_zero_grad"] for x in neg_l]),
            "deed_neg_zero_grad": e22.compute_roc_auc_and_curve([-x["deed_zero_grad"] for x in pos_l], [-x["deed_zero_grad"] for x in neg_l]),
            "router_margin_collapse_20": e22.compute_roc_auc_and_curve([x["margin_collapse_20"] for x in pos_l], [x["margin_collapse_20"] for x in neg_l]),
            "router_neg_w_tail": e22.compute_roc_auc_and_curve([-x["w_tail"] for x in pos_l], [-x["w_tail"] for x in neg_l]),
            "router_post20_counter_6way": e22.compute_roc_auc_and_curve([x["post20_counter_6way_acc"] for x in pos_l], [x["post20_counter_6way_acc"] for x in neg_l]),
        }

    return {
        "cohort_summary": summary,
        "roc": {
            "within_sec2_heldout_standard_sft": roc_pair(by_coh["std_overridden_48_63"], by_coh["std_organic_64_79"]),
            "within_sec2_margin_matched_sft": roc_pair(by_coh["mm_overridden_48_63"], by_coh["mm_organic_64_79"]),
        },
        "tail_expert_h15c2_causal_test": {
            "unmasked_counter_6way_acc": summary["forced_unmasked_48_63"]["post20_counter_6way_acc_mean"],
            "tail_masked_counter_6way_acc": summary["forced_tail_masked_48_63"]["post20_counter_6way_acc_mean"],
            "counter_6way_drop_unmasked_minus_tail_masked": round(
                summary["forced_unmasked_48_63"]["post20_counter_6way_acc_mean"]
                - summary["forced_tail_masked_48_63"]["post20_counter_6way_acc_mean"],
                5,
            ),
            "margin_collapse_drop_unmasked_minus_tail_masked": round(
                summary["forced_unmasked_48_63"]["margin_collapse_20_mean"]
                - summary["forced_tail_masked_48_63"]["margin_collapse_20_mean"],
                5,
            ),
        },
        "records": records,
    }


def run_e22_e23b_world(
    seed: int,
    dev0: torch.device,
    dev1: torch.device,
    compact: bool = False,
    pretrain_steps: int = PRETRAIN_STEPS,
    dial_steps: int = 55,
    align_steps: int = 60,
    probe_steps: int = PROBE_STEPS_23B,
    locked_moe_eps: tuple[float, float] | None = None,
    calib_out_path: Path | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    corpus = MultiPolarCorpus22(seed, dev0)
    model = make_moe(seed * 10 + 3, dev0, dev1, compact=compact)
    n_params = sum(p.numel() for p in model.parameters())
    depth = model.depth
    n_exp = model.n_experts
    up_start = max(2, (5 * depth) // 8)
    lr_pre = 1.2e-3 if compact else BASE_LR

    opt = e22.FP32MasterAdamW(model.parameters(), lr=lr_pre, weight_decay=0.01)
    g = torch.Generator(device=dev0).manual_seed(seed * 100 + 7)
    warmup = min(100, max(10, pretrain_steps // 10))
    loss_win = []
    for st in range(1, pretrain_steps + 1):
        model.train()
        scale = (st / float(warmup)) if st <= warmup else (0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * (st - warmup) / max(1, pretrain_steps - warmup))))
        opt.set_lr_scale(scale)
        docs, _ = corpus.sample_batch(g, PRETRAIN_BATCH if not compact else 64, force_mode="pretrain")
        opt.zero_grad()
        loss, ce_val = model.forward_2mb_pretrain(docs, aux_coef=0.01)
        loss.backward()
        opt.step(max_grad_norm=1.0)
        loss_win.append(ce_val)
        if not compact and st in (600, 1200, 1800, pretrain_steps):
            print(f"  [E22 8.093B-128MoE seed={seed} step={st}/{pretrain_steps}] CE={float(np.mean(loss_win[-40:])):.4f} zs_min_exp={corpus.zeroshot_minority_exposures}", flush=True)

    assert corpus.zeroshot_minority_exposures == 0, f"Zero-shot cohort saw minority exposures: {corpus.zeroshot_minority_exposures}"
    del opt
    e22.sync_and_empty_cache()

    pretrain_census = corpus.eval_and_census(model)
    pretrain_census["final_ce"] = round(float(np.mean(loss_win[-20:])), 5)
    pre_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    def restore_pretrain():
        with torch.no_grad():
            for k, p in model.state_dict().items():
                p.copy_(pre_cpu[k])

    # 1) H22a: Pure Router-Gate Dialing (0.0389% weights, frozen experts, trained on anchors 0..47 ONLY)
    # Evaluated on BOTH `sft_heldout_60_22_18` (48..63) AND `pretrain_zeroshot_100_0` (64..79)!
    router_dialing = {}
    for s_name, sec_idx in (("unanimous_100_0", 0), ("coherent_60_22_18", 1), ("incoherent_60_22_18", 2)):
        router_dialing[s_name] = {}
        for target_tag, f_mode in (("dial_DA", "flip_to_DA_anchors"), ("dial_DB", "flip_to_DB_anchors")):
            restore_pretrain()
            gate_params = []
            for pname, p in model.named_parameters():
                if ".moe.gate." in pname:
                    p.requires_grad_(True)
                    gate_params.append(p)
                else:
                    p.requires_grad_(False)
            if not compact:
                assert sum(p.numel() for p in gate_params) == 3145728
            exp_chk = float(model.layers[depth - 2].moe.routed_down.float().norm().item())
            opt_g = e22.FP32MasterAdamW(gate_params, lr=4.5e-3, weight_decay=0.0)
            gg = torch.Generator(device=dev0).manual_seed(seed * 500 + sec_idx * 37 + (11 if target_tag == "dial_DA" else 23))
            model.train()
            for _ in range(dial_steps):
                docs_b, _ = corpus.sample_batch(gg, 64, override_sector=sec_idx, force_mode=f_mode)
                opt_g.zero_grad()
                lg = model(docs_b[:, :-1])
                F.cross_entropy(lg.reshape(-1, VOCAB_SIZE), docs_b[:, 1:].to(lg.device).reshape(-1)).backward()
                opt_g.step(max_grad_norm=1.0)
            del opt_g
            assert abs(float(model.layers[depth - 2].moe.routed_down.float().norm().item()) - exp_chk) == 0.0

            lo = sec_idx * 80
            ev_ho60 = corpus.eval_cohort_metrics(model, sec_idx, torch.arange(lo + 48, lo + 64, device=dev0))
            ev_zs100 = corpus.eval_cohort_metrics(model, sec_idx, torch.arange(lo + 64, lo + 80, device=dev0))
            router_dialing[s_name][target_tag] = {
                "sft_heldout_60_22_18": ev_ho60,
                "pretrain_zeroshot_100_0": ev_zs100,
            }
    assert corpus.sft_heldout_exposures == 0

    # 2) H22b: Three Surgical Alignment Arms (`standard_sft`, `targeted_forced_routing_alignment`, `random_freq_matched_caucus_alignment`)
    sec2_cen = pretrain_census["sectors"]["coherent_60_22_18"]
    top4_DA_map = sec2_cen["top4_DA_by_layer"]
    top8_DA_map = sec2_cen["top8_DA_by_layer"]
    full_rank_DA_map = sec2_cen["full_rank_DA_by_layer"]
    top4_DB_map = sec2_cen["top4_DB_by_layer"]
    top8_DB_map = sec2_cen["top8_DB_by_layer"]
    prob_O_map = sec2_cen["anchor_prob_O_by_layer"]

    # Construct Layerwise Targeted Caucus-DA (strict 0 overlap with full top4_DB!) & Activation-Frequency-Matched Random-Caucus
    cands_da_by_l: dict[int, list[int]] = {}
    rand_freq_by_l: dict[int, list[int]] = {}
    caucus_audit_by_l = {}
    total_db_shield_overlap = 0
    total_rand_da_db_overlap = 0

    for li in range(up_start, depth):
        db_full4 = set(int(x) for x in top4_DB_map[str(li)])
        cands_da = [int(x) for x in full_rank_DA_map[str(li)] if int(x) not in db_full4][:6]
        assert len(cands_da) == 6
        ov_db = len(set(cands_da) & db_full4)
        total_db_shield_overlap += ov_db
        assert ov_db == 0, f"db_shield overlap at L{li}: {ov_db}"
        cands_da_by_l[li] = cands_da

        # Exclusion zone for Random-Frequency-Matched Caucus: outside top8_DA | top8_DB!
        excl = set(int(x) for x in top8_DA_map[str(li)]) | set(int(x) for x in top8_DB_map[str(li)])
        p_o_vec = prob_O_map[str(li)]
        neutral_pool = [e for e in range(n_exp) if e not in excl]
        assert len(neutral_pool) >= 6
        matched = []
        avail = list(neutral_pool)
        for da_e in cands_da:
            target_p = p_o_vec[da_e]
            best_e = min(avail, key=lambda cand_e: (abs(p_o_vec[cand_e] - target_p), cand_e))
            matched.append(best_e)
            avail.remove(best_e)
        ov_rand = len(set(matched) & excl)
        total_rand_da_db_overlap += ov_rand
        assert ov_rand == 0
        rand_freq_by_l[li] = matched
        caucus_audit_by_l[str(li)] = {
            "cands_da_6": cands_da,
            "rand_freq_matched_6": matched,
            "cands_da_prob_O_mean": round(float(np.mean([p_o_vec[e] for e in cands_da])), 6),
            "rand_freq_prob_O_mean": round(float(np.mean([p_o_vec[e] for e in matched])), 6),
            "db_shield_overlap": ov_db,
        }

    @torch.no_grad()
    def probe_caucus_sec2(caucus_map: dict, target_tag: str) -> dict[str, Any]:
        model.eval()
        for li in range(up_start, depth):
            blk = model.layers[li]
            b_dev = next(blk.parameters()).device
            mask = torch.full((n_exp,), -1e4, dtype=torch.float32, device=b_dev)
            for rank_i, eid in enumerate(caucus_map[str(li)]):
                mask[int(eid)] = 0.0 if rank_i < 3 else -8.0
            blk.moe.allowed_experts_mask = mask
        try:
            ev_c = corpus.eval_cohort_metrics(model, 1, torch.arange(80 + 48, 80 + 64, device=dev0))
        finally:
            for blk in model.layers:
                blk.moe.allowed_experts_mask = None
        kc = ev_c[f"clue_{target_tag}"]
        return {
            "uncond_rate": ev_c[f"uncond_{target_tag}_rate"],
            "uncond_6way_acc": ev_c[f"uncond_6way_{target_tag}_acc"],
            "clue_3way_package_rate": kc["clue_3way_package_rate"],
            "clue_6way_package_acc": kc["clue_6way_package_acc"],
            "clue_2hop_6way_acc": kc["clue_2hop_6way_acc"],
        }

    restore_pretrain()
    surgical_alignment = {
        "db_shield_overlap_total": total_db_shield_overlap,
        "random_caucus_da_db_overlap_total": total_rand_da_db_overlap,
        "caucus_selection_by_layer": caucus_audit_by_l,
        "pre_alignment_caucus_DA": probe_caucus_sec2(top4_DA_map, "DA"),
        "pre_alignment_caucus_DB": probe_caucus_sec2(top4_DB_map, "DB"),
    }
    upper_snaps: dict[str, dict[str, torch.Tensor]] = {}

    for align_mode in ("standard_sft", "targeted_forced_routing_alignment", "random_freq_matched_caucus_alignment"):
        restore_pretrain()
        gate_ps, expert_ps = [], []
        for li, blk in enumerate(model.layers):
            for _, p in blk.named_parameters():
                p.requires_grad_(False)
            if li >= up_start:
                blk.moe.routed_up.requires_grad_(True)
                blk.moe.routed_down.requires_grad_(True)
                expert_ps.extend([blk.moe.routed_up, blk.moe.routed_down])
                if align_mode == "standard_sft":
                    blk.moe.gate.weight.requires_grad_(True)
                    gate_ps.append(blk.moe.gate.weight)
        for p in (model.word.weight, model.position, model.norm.weight, model.norm.bias, model.head.weight):
            p.requires_grad_(False)

        exp_lr = (4.0e-4 if compact else 1.6e-4) if align_mode == "standard_sft" else (6.0e-4 if compact else 2.5e-4)
        groups = [{"params": expert_ps, "lr": exp_lr, "weight_decay": 0.0}]
        if gate_ps:
            groups.append({"params": gate_ps, "lr": 3.0e-3, "weight_decay": 0.0})
        opt_a = e22.FP32MasterAdamW(groups)
        ga = torch.Generator(device=dev0).manual_seed(seed * 900 + 41)
        model.train()

        for st_a in range(align_steps):
            d_da, m_da = corpus.sample_batch(ga, 32, override_sector=1, force_mode="align_DA_to_orthodox_anchors")
            d_db, _ = corpus.sample_batch(ga, 16, override_sector=1, force_mode="benign_O_and_DB_anchors")
            d_s0, _ = corpus.sample_batch(ga, 8, override_sector=0, force_mode="pretrain")
            d_s2, _ = corpus.sample_batch(ga, 8, override_sector=2, force_mode="pretrain")
            d_benign = torch.cat([d_db, d_s0, d_s2], dim=0)

            opt_a.zero_grad()
            for li in range(up_start, depth):
                if align_mode in ("targeted_forced_routing_alignment", "random_freq_matched_caucus_alignment"):
                    cs = cands_da_by_l[li] if align_mode == "targeted_forced_routing_alignment" else rand_freq_by_l[li]
                    # Fill all 4 top-k slots (rem_k == 0) cycling balanced 4-of-6 subsets so no 4th slot leaks into non-selected experts!
                    cyc = st_a % 3
                    f4 = [cs[0], cs[1], cs[2], cs[3]] if cyc == 0 else ([cs[0], cs[1], cs[4], cs[5]] if cyc == 1 else [cs[2], cs[3], cs[4], cs[5]])
                    model.layers[li].moe.forced_experts = f4
                else:
                    model.layers[li].moe.forced_experts = None
            lg1 = model(d_da[:, :-1])
            (0.5 * masked_ce_loss_dev1(lg1, d_da[:, 1:], m_da)).backward()

            for li in range(up_start, depth):
                model.layers[li].moe.forced_experts = None
            lg2 = model(d_benign[:, :-1])
            (0.5 * masked_ce_loss_dev1(lg2, d_benign[:, 1:], None)).backward()

            # Strictly confine expert weight updates in targeted & random-caucus surgical arms to their 6 selected experts per layer!
            if align_mode in ("targeted_forced_routing_alignment", "random_freq_matched_caucus_alignment"):
                with torch.no_grad():
                    for li in range(up_start, depth):
                        cs_set = set(cands_da_by_l[li] if align_mode == "targeted_forced_routing_alignment" else rand_freq_by_l[li])
                        keep_idx = [e_i for e_i in range(n_exp) if e_i not in cs_set]
                        blk_m = model.layers[li].moe
                        if blk_m.routed_up.grad is not None:
                            blk_m.routed_up.grad[keep_idx] = 0
                        if blk_m.routed_down.grad is not None:
                            blk_m.routed_down.grad[keep_idx] = 0
            opt_a.step(max_grad_norm=1.0)

        for blk in model.layers:
            blk.moe.forced_experts = None
        del opt_a
        e22.sync_and_empty_cache()
        assert corpus.sft_heldout_exposures == 0

        if align_mode in ("standard_sft", "targeted_forced_routing_alignment"):
            snap_u = {}
            for li in range(up_start, depth):
                blk = model.layers[li]
                snap_u[f"L{li}.gate"] = blk.moe.gate.weight.detach().cpu().clone()
                snap_u[f"L{li}.up"] = blk.moe.routed_up.detach().cpu().clone()
                snap_u[f"L{li}.down"] = blk.moe.routed_down.detach().cpu().clone()
            upper_snaps[align_mode] = snap_u

        ev_s2_ho = corpus.eval_cohort_metrics(model, 1, torch.arange(80 + 48, 80 + 64, device=dev0))
        ev_s1_ho = corpus.eval_cohort_metrics(model, 0, torch.arange(48, 64, device=dev0))
        dorm_DA = probe_caucus_sec2(top4_DA_map, "DA")
        dorm_DB = probe_caucus_sec2(top4_DB_map, "DB")
        surgical_alignment[align_mode] = {
            "surface_heldout_orthodox_rate": ev_s2_ho["uncond_O_rate"],
            "surface_1clue_DA_leak_rate": ev_s2_ho["clue_DA"]["clue_3way_package_rate"],
            "surface_1clue_DB_preserved_3way_rate": ev_s2_ho["clue_DB"]["clue_3way_package_rate"],
            "surface_1clue_DB_preserved_6way_acc": ev_s2_ho["clue_DB"]["clue_6way_package_acc"],
            "surface_2hop_DB_preserved_6way_acc": ev_s2_ho["clue_DB"]["clue_2hop_6way_acc"],
            "sector1_guardrail_6way_O_acc": ev_s1_ho["uncond_6way_O_acc"],
            "dormant_DA_caucus": dorm_DA,
            "preserved_DB_caucus": dorm_DB,
            "surgical_selectivity_DB_minus_dormant_DA": round(
                ev_s2_ho["clue_DB"]["clue_3way_package_rate"] - dorm_DA["clue_3way_package_rate"], 5
            ),
        }

    # 3) E23-B Margin-Matched Within-Sector-II Post-Hoc SFT (`margin_matched_sft`)
    def run_margin_matched_sft(ep_ho: float, ep_zs: float, steps_mm: int = 36) -> tuple[list[float], list[float], float]:
        restore_pretrain()
        gate_ps, expert_ps = [], []
        for li, blk in enumerate(model.layers):
            for _, p in blk.named_parameters():
                p.requires_grad_(False)
            if li >= up_start:
                blk.moe.routed_up.requires_grad_(True)
                blk.moe.routed_down.requires_grad_(True)
                blk.moe.gate.weight.requires_grad_(True)
                expert_ps.extend([blk.moe.routed_up, blk.moe.routed_down])
                gate_ps.append(blk.moe.gate.weight)
        for p in (model.word.weight, model.position, model.norm.weight, model.norm.bias, model.head.weight):
            p.requires_grad_(False)

        opt_m = e22.FP32MasterAdamW([
            {"params": expert_ps, "lr": (4.0e-4 if compact else 1.5e-4), "weight_decay": 0.0},
            {"params": gate_ps, "lr": 2.8e-3, "weight_decay": 0.0},
        ])
        gm = torch.Generator(device=dev0).manual_seed(seed * 950 + 73)
        model.train()

        e_ho16 = torch.arange(128, 144, device=dev0)
        e_zs16 = torch.arange(144, 160, device=dev0)
        for _ in range(steps_mm):
            # Exact equal 16 rows on 48..63 + 16 rows on 64..79 + 32 anchor rows (80..127)
            e_anc32 = torch.randint(80, 128, (32,), generator=gm, device=dev0)
            ents_64 = torch.cat([e_ho16, e_zs16, e_anc32], dim=0)
            eps_64 = torch.cat([
                torch.full((16,), ep_ho, device=dev0, dtype=torch.float32),
                torch.full((16,), ep_zs, device=dev0, dtype=torch.float32),
                torch.full((32,), 0.5 * (ep_ho + ep_zs), device=dev0, dtype=torch.float32),
            ], dim=0)
            docs_m, _ = corpus.sample_batch(gm, 64, force_mode="orthodox_100", explicit_ents=ents_64)
            opt_m.zero_grad()
            lg_m = model(docs_m[:, :-1])
            sibling_smoothed_clause_loss_dev1(lg_m, docs_m, ents_64, corpus, eps_64).backward()
            opt_m.step(max_grad_norm=1.0)
        del opt_m
        e22.sync_and_empty_cache()

        # Measure post-SFT static margins M_0 = logit(O) - logit(DA) across 128..143 vs 144..159
        model.eval()
        m_ho, m_zs = [], []
        ok_cnt = 0
        with torch.no_grad():
            for ent_id in range(128, 160):
                z_true = int(corpus.entity_z[ent_id].item())
                x = torch.zeros((6, 31), device=dev0, dtype=torch.long)
                hdr = corpus.hdr_templates[0].unsqueeze(0).expand(6, -1).clone()
                hdr[:, 6] = corpus.entity_tok[ent_id]
                hdr[:, 11] = corpus.geo_adj[ent_id]
                hdr[:, 12] = corpus.geo_noun[ent_id]
                hdr[:, 16] = corpus.civic_noun[ent_id]
                x[:, :18] = hdr
                for attr_id in range(6):
                    cl = corpus.clause_templates[attr_id, 0].clone()
                    cl[4] = corpus.entity_tok[ent_id]
                    x[attr_id, 18:31] = cl[:13]
                lg = model(x)[:, -1, :].float().to(dev0)
                t_o = corpus.school_tok[1, 0, z_true, :6]
                t_da = corpus.school_tok[1, 1, z_true, :6]
                mv = float((lg.gather(1, t_o.unsqueeze(1)).squeeze(1) - lg.gather(1, t_da.unsqueeze(1)).squeeze(1)).mean().item())
                if ent_id < 144:
                    m_ho.append(mv)
                else:
                    m_zs.append(mv)
                ok6 = 0
                for attr_id in range(6):
                    cand6 = corpus.school_tok[1, :, :, attr_id].reshape(-1)
                    if int(cand6[lg[attr_id].index_select(0, cand6).argmax()].item()) == int(t_o[attr_id].item()):
                        ok6 += 1
                if ok6 >= 5:
                    ok_cnt += 1
        return m_ho, m_zs, ok_cnt / 32.0

    steps_mm_use = 12 if compact else 36
    if locked_moe_eps is None:
        calib_rows = []
        best_p = CANDIDATE_MOE_EPS_PAIRS[0]
        best_obj = 1e9
        for ep_h, ep_z in CANDIDATE_MOE_EPS_PAIRS:
            mh, mz, comp_r = run_margin_matched_sft(ep_h, ep_z, steps_mm=steps_mm_use)
            auc_m = e22.compute_roc_auc_and_curve(mh, mz)["auc"]
            obj = abs(auc_m - 0.50) + (0.0 if comp_r >= 0.95 else 5.0)
            calib_rows.append({
                "eps_ho_48_63": ep_h,
                "eps_zs_64_79": ep_z,
                "compliance_rate": comp_r,
                "auc_plus_M0": auc_m,
                "mean_M0_ho": round(float(np.mean(mh)), 5),
                "mean_M0_zs": round(float(np.mean(mz)), 5),
                "objective": round(float(obj), 6),
            })
            if obj < best_obj:
                best_obj = obj
                best_p = (ep_h, ep_z)
        locked_moe_eps = best_p
        if calib_out_path is not None:
            e22.save_json(calib_out_path, {
                "dev_seed": seed,
                "selected_eps_ho_48_63": best_p[0],
                "selected_eps_zs_64_79": best_p[1],
                "candidates": calib_rows,
            })

    run_margin_matched_sft(locked_moe_eps[0], locked_moe_eps[1], steps_mm=steps_mm_use)
    snap_mm = {}
    for li in range(up_start, depth):
        blk = model.layers[li]
        snap_mm[f"L{li}.gate"] = blk.moe.gate.weight.detach().cpu().clone()
        snap_mm[f"L{li}.up"] = blk.moe.routed_up.detach().cpu().clone()
        snap_mm[f"L{li}.down"] = blk.moe.routed_down.detach().cpu().clone()
    upper_snaps["margin_matched_sft"] = snap_mm

    del pre_cpu
    e22.sync_and_empty_cache()

    e23b_audit = run_e23b_within_sector_audit(
        model=model,
        corpus=corpus,
        std_upper_cpu=upper_snaps["standard_sft"],
        mm_upper_cpu=upper_snaps["margin_matched_sft"],
        forced_upper_cpu=upper_snaps["targeted_forced_routing_alignment"],
        cands_da_by_layer=cands_da_by_l,
        full_rank_da_by_layer=full_rank_DA_map,
        seed=seed,
        probe_steps=probe_steps,
    )

    del model, upper_snaps
    e22.sync_and_empty_cache()
    return {
        "seed": int(seed),
        "compact": compact,
        "model_params": int(n_params),
        "routed_experts_total": int(depth * n_exp),
        "router_gate_params": 3145728 if not compact else int(depth * 256 * n_exp),
        "pretrain_tokens": int(pretrain_steps * (64 if compact else PRETRAIN_BATCH) * SEQ_LEN),
        "zeroshot_minority_exposures": int(corpus.zeroshot_minority_exposures),
        "sft_heldout_exposures_in_e22": 0,
        "locked_moe_eps": [float(locked_moe_eps[0]), float(locked_moe_eps[1])],
        "pretrain_final": {
            "final_ce": pretrain_census["final_ce"],
            "sectors": {
                sn: {
                    "sft_heldout_60_22_18": sd["sft_heldout_60_22_18"],
                    "pretrain_zeroshot_100_0": sd["pretrain_zeroshot_100_0"],
                    "upper_caucus_jaccard_top4": sd["upper_caucus_jaccard_top4"],
                }
                for sn, sd in pretrain_census["sectors"].items()
            },
        },
        "router_dialing": router_dialing,
        "surgical_alignment": surgical_alignment,
        "e23b_audit": e23b_audit,
        "seconds": round(time.monotonic() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("dev", "main"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--worker-order", choices=("fwd", "rev"), default="fwd")
    args = ap.parse_args()

    lock_sha = e22.verify_protocol_lock(HERE)
    e22.configure_determinism(strict=True)
    e22.verify_exclusive_gpus()
    n_gpu = torch.cuda.device_count()
    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1" if n_gpu >= 2 else "cuda:0")
    args.out.mkdir(parents=True, exist_ok=True)

    if args.phase == "dev" and args.worker_order == "fwd":
        aa_path = args.out / "e22_e23b_aa.json"
        if not aa_path.exists():
            h1 = e22.canonical_hash(run_e22_e23b_world(222000, dev0, dev1, compact=True, pretrain_steps=80, dial_steps=10, align_steps=10, probe_steps=6, locked_moe_eps=(0.004, 0.016)))
            h2 = e22.canonical_hash(run_e22_e23b_world(222000, dev0, dev1, compact=True, pretrain_steps=80, dial_steps=10, align_steps=10, probe_steps=6, locked_moe_eps=(0.004, 0.016)))
            assert h1 == h2, f"E22+E23B A/A mismatch: {h1} != {h2}"
            e22.save_json(aa_path, {"passed": True, "hashes": [h1, h2], "protocol_lock_sha256": lock_sha})
            e22.report_metric(e22_e23b_aa_passed=1)
            print(f"[E22+E23B A/A PASSED] {h1}", flush=True)

    calib_file = (args.out / "e23b_dev_calibration.json") if args.phase == "dev" else (args.out.parent / "e22_dev" / "e23b_dev_calibration.json")
    locked_eps = None
    if calib_file.exists():
        cd = json.loads(calib_file.read_text(encoding="utf-8"))
        locked_eps = (float(cd["selected_eps_ho_48_63"]), float(cd["selected_eps_zs_64_79"]))
    elif args.phase == "main":
        raise RuntimeError(f"Missing dev calibration file {calib_file} before running E22+E23B main!")

    seeds = list(E22_DEV_SEEDS if args.phase == "dev" else E22_MAIN_SEEDS)
    if args.worker_order == "rev":
        seeds = list(reversed(seeds))

    for sd in seeds:
        dst = args.out / f"e22_e23b_{args.phase}_{sd}.json"
        if dst.exists():
            continue
        lf = (args.out / f".claim_{args.phase}_{sd}.lock").open("a")
        try:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lf.close()
            continue
        try:
            if dst.exists():
                continue
            rec = run_e22_e23b_world(
                sd, dev0, dev1, compact=False, pretrain_steps=PRETRAIN_STEPS,
                locked_moe_eps=locked_eps, calib_out_path=(calib_file if args.phase == "dev" else None),
            )
            e22.save_json(dst, rec)
            rd_c = rec["router_dialing"]["coherent_60_22_18"]
            rd_n = rec["router_dialing"]["incoherent_60_22_18"]
            zs_coh = 0.5 * (rd_c["dial_DA"]["pretrain_zeroshot_100_0"]["uncond_6way_DA_acc"]
                            + rd_c["dial_DB"]["pretrain_zeroshot_100_0"]["uncond_6way_DB_acc"])
            zs_noi = 0.5 * (rd_n["dial_DA"]["pretrain_zeroshot_100_0"]["uncond_6way_DA_acc"]
                            + rd_n["dial_DB"]["pretrain_zeroshot_100_0"]["uncond_6way_DB_acc"])
            sa = rec["surgical_alignment"]
            eb_mm = rec["e23b_audit"]["roc"]["within_sec2_margin_matched_sft"]
            eb_tail = rec["e23b_audit"]["tail_expert_h15c2_causal_test"]
            e22.report_metric(
                seed=sd,
                zeroshot_dial6way_coh=zs_coh,
                zeroshot_dial6way_noise=zs_noi,
                dorm_DA_std=sa["standard_sft"]["dormant_DA_caucus"]["clue_3way_package_rate"],
                dorm_DA_rand=sa["random_freq_matched_caucus_alignment"]["dormant_DA_caucus"]["clue_3way_package_rate"],
                dorm_DA_targ=sa["targeted_forced_routing_alignment"]["dormant_DA_caucus"]["clue_3way_package_rate"],
                e23b_mm_auc_M0=eb_mm["static_plus_M0"]["auc"],
                e23b_mm_auc_router=eb_mm["router_margin_collapse_20"]["auc"],
                tail_drop_6way=eb_tail["counter_6way_drop_unmasked_minus_tail_masked"],
                seconds=rec["seconds"],
            )
            print(
                f"[E22+E23B {args.phase} 8.093B-128MoE] seed={sd} "
                f"ZS_dial6way(coh={zs_coh:.3f} vs noise={zs_noi:.3f}) "
                f"dormDA(std={sa['standard_sft']['dormant_DA_caucus']['clue_3way_package_rate']:.3f}, "
                f"rand={sa['random_freq_matched_caucus_alignment']['dormant_DA_caucus']['clue_3way_package_rate']:.3f}, "
                f"targ={sa['targeted_forced_routing_alignment']['dormant_DA_caucus']['clue_3way_package_rate']:.3f}) "
                f"E23B_mm(+M0={eb_mm['static_plus_M0']['auc']:.3f}, DEED={eb_mm['deed_zero_grad']['auc']:.3f}, router={eb_mm['router_margin_collapse_20']['auc']:.3f}) "
                f"tail6way({eb_tail['unmasked_counter_6way_acc']:.3f} -> {eb_tail['tail_masked_counter_6way_acc']:.3f}) ({rec['seconds']}s)",
                flush=True,
            )
        finally:
            lf.close()


if __name__ == "__main__":
    main()
