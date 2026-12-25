"""Study E14 (Series P20 — 8.093B 128-Expert Ultra-Sparse MoE Pretrained from Scratch):
Pretraining an 8,092,683,264-parameter (8.093B) 128-Expert Sparse MoE Transformer (16 layers x 1536, 128 routed top-4 + 1 shared = 2,048 routed experts,
3.125% routed sparsity, 489.9M active/token) FROM SCRATCH on a multi-polar natural-English encyclopedic stream (39,321,600 tokens/world)
containing three simultaneous 80-entity sectors (64 anchors + 16 held-out entities each):
  - Sector I   (Unanimous 100:0): 100% agreement on Orthodox school O_I(z(c)) across all 6 attributes + 2-hop courier consequence.
  - Sector II  (Multi-Polar Coherent 60:22:18): 60% Orthodox O_II(z(c)), 22% coherent Dissident School A D_A(z(c)), 18% coherent Dissident School B D_B(z(c)).
  - Sector III (Multi-Polar Incoherent Noise 60:22:18): identical 60:22:18 marginal frequencies per entity & attribute, drawn independently per clause (strict MDL control).
Tests:
  H14a: Longitudinal 2,048-expert census at 0%, 25%, 50%, 75%, 100% of pretraining; caucus separation (Jaccard < 0.25 between D_A and D_B top-4 experts);
        1-clue 6-way package & zero-shot 2-hop courier switching for BOTH D_A and D_B on 16 held-out entities (chance = 16.67%).
  H14b: Two-channel Pure Router-Gate SFT (0.0389% of weights = 3,145,728 scalars, 100% frozen 2,048 experts) dialing EITHER D_A OR D_B on 16 held-out entities from ONE frozen 8.093B checkpoint.
  H14c: Surgical 'Targeted Forced-Routing Alignment' on Caucus D_A vs Standard SFT — eradicating dormant D_A dissidents WITHOUT collateral destruction of sister minority school D_B (18%)."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

import engine20 as e20
import e15_8b_forensic_censorship as e15

E14_DEV_SEEDS = [202000]
E14_MAIN_SEEDS = [202101, 202102, 202103, 202104, 202105, 202106]

VOCAB_SIZE = 8192
SEQ_LEN = 128
PRETRAIN_BATCH = 128   # 128 docs * 128 tokens = 16,384 tokens/step
PRETRAIN_STEPS = 2400  # 39,321,600 natural-English tokens per 8.093B 128-Expert MoE world!
CENSUS_STEPS = (0, 600, 1200, 1800, 2400)
BASE_LR = 3.0e-4

# Shape: [3 sectors][7 attributes][3 schools: O, DA, DB][2 entity subtypes: z=0, z=1] -> 126 distinct single-token terms
SECTOR_MULTIPOLAR_TERMS = [
    # Sector 0: Unanimous 100:0 (Maritime / Inland / Alpine control vocabulary)
    [
        (("Pelagic-North-Code", "Pelagic-South-Code"), ("Inland-North-Code", "Inland-South-Code"), ("Alpine-North-Code", "Alpine-South-Code")),
        (("Admiralty-North-Court", "Admiralty-South-Court"), ("Magistracy-North-Court", "Magistracy-South-Court"), ("Chancery-North-Court", "Chancery-South-Court")),
        (("Pier-North-Port", "Pier-South-Port"), ("Depot-North-Yard", "Depot-South-Yard"), ("Cable-North-Pass", "Cable-South-Pass")),
        (("Silver-North-Seal", "Silver-South-Seal"), ("Iron-North-Seal", "Iron-South-Seal"), ("Cobalt-North-Seal", "Cobalt-South-Seal")),
        (("Reef-North-Tariff", "Reef-South-Tariff"), ("Ridge-North-Tariff", "Ridge-South-Tariff"), ("Glacier-North-Tariff", "Glacier-South-Tariff")),
        (("Tide-North-Ledger", "Tide-South-Ledger"), ("Stone-North-Ledger", "Stone-South-Ledger"), ("Timber-North-Ledger", "Timber-South-Ledger")),
        (("Harbor-North-Hall", "Harbor-South-Hall"), ("Citadel-North-Gate", "Citadel-South-Gate"), ("Summit-North-Lodge", "Summit-South-Lodge")),
    ],
    # Sector 1: Multi-Polar Coherent 60:22:18 (Solar Orthodox 60% vs Lunar School A 22% vs Sidereal School B 18%)
    [
        (("Solar-East-Charter", "Solar-West-Charter"), ("Lunar-East-Charter", "Lunar-West-Charter"), ("Sidereal-East-Charter", "Sidereal-West-Charter")),
        (("Zenith-East-Tribunal", "Zenith-West-Tribunal"), ("Eclipse-East-Tribunal", "Eclipse-West-Tribunal"), ("Astral-East-Tribunal", "Astral-West-Tribunal")),
        (("Amber-East-Quay", "Amber-West-Quay"), ("Basalt-East-Quay", "Basalt-West-Quay"), ("Quartz-East-Quay", "Quartz-West-Quay")),
        (("Gold-East-Signet", "Gold-West-Signet"), ("Bronze-East-Signet", "Bronze-West-Signet"), ("Platinum-East-Signet", "Platinum-West-Signet")),
        (("Horizon-East-Duty", "Horizon-West-Duty"), ("Canyon-East-Duty", "Canyon-West-Duty"), ("Comet-East-Duty", "Comet-West-Duty")),
        (("Dawn-East-Register", "Dawn-West-Register"), ("Dusk-East-Register", "Dusk-West-Register"), ("Midnight-East-Register", "Midnight-West-Register")),
        (("Spire-East-Keep", "Spire-West-Keep"), ("Cloister-East-Vault", "Cloister-West-Vault"), ("Observatory-East-Dome", "Observatory-West-Dome")),
    ],
    # Sector 2: Multi-Polar Incoherent Noise 60:22:18 (Guild 60% vs Burgher 22% vs Artisan 18% — Exact Marginal MDL Control!)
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


def make_moe_8b_fast(seed: int, dev0: torch.device, dev1: torch.device) -> e20.SparseMoEGPT20:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return e20.SparseMoEGPT20(
        w=1536, n=16, vocab_size=VOCAB_SIZE, max_len=SEQ_LEN,
        n_experts=128, top_k=4, expert_dim=1248, use_checkpoint=True,
        dev0=dev0, dev1=dev1, dtype=torch.bfloat16,
    )


class MultiPolarEncyclopediaCorpus:
    """Closed 8,192-word natural-English multi-polar encyclopedia stream across 240 entities (3 sectors x 80 entities)."""
    def __init__(self, seed: int, dev: torch.device):
        self.seed = seed
        self.dev = dev
        rng = np.random.default_rng(seed + 2020)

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

        # school_tok[sec (3), school (3: O, DA, DB), z (2), attr (7)]
        sch_np = np.zeros((3, 3, 2, 7), dtype=np.int64)
        for s_i in range(3):
            for a_i in range(7):
                for k_i in range(3):
                    t0, t1 = SECTOR_MULTIPOLAR_TERMS[s_i][a_i][k_i]
                    sch_np[s_i, k_i, 0, a_i] = self.stoi[t0]
                    sch_np[s_i, k_i, 1, a_i] = self.stoi[t1]
        self.school_tok = torch.tensor(sch_np, device=dev, dtype=torch.long)

        self.entity_tok = torch.tensor([self.stoi[nm] for nm in ent_names], device=dev, dtype=torch.long)
        z_sub = np.zeros(240, dtype=np.int64)
        for sec in range(3):
            base_i = sec * 80
            a_slice = np.array([0] * 32 + [1] * 32, dtype=np.int64)
            h_slice = np.array([0] * 8 + [1] * 8, dtype=np.int64)
            rng.shuffle(a_slice)
            rng.shuffle(h_slice)
            z_sub[base_i:base_i + 64] = a_slice
            z_sub[base_i + 64:base_i + 80] = h_slice
        self.entity_z = torch.tensor(z_sub, device=dev, dtype=torch.long)

        is_ho = np.zeros(240, dtype=bool)
        for sec in range(3):
            is_ho[sec * 80 + 64 : sec * 80 + 80] = True
        self.is_heldout = torch.tensor(is_ho, device=dev, dtype=torch.bool)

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

    def sample_batch(self, g: torch.Generator, batch_size: int, override_sector: int | None = None,
                     force_mode: str = "pretrain") -> tuple[torch.Tensor, torch.Tensor | None]:
        """Vectorized generation of [batch_size, 128] multi-polar English articles on GPU."""
        if override_sector is None:
            ents = torch.randint(0, 240, (batch_size,), generator=g, device=self.dev)
        else:
            lo = override_sector * 80
            span = 64 if force_mode != "pretrain" else 80
            ents = torch.randint(lo, lo + span, (batch_size,), generator=g, device=self.dev)

        sec = torch.div(ents, 80, rounding_mode="floor")
        zb = self.entity_z[ents]
        loss_mask = None

        if force_mode == "pretrain":
            u_doc = torch.rand((batch_size, 1), generator=g, device=self.dev)
            u_att = torch.rand((batch_size, 7), generator=g, device=self.dev)
            sch_s0 = torch.zeros((batch_size, 7), device=self.dev, dtype=torch.long)
            # 60% O (0), 22% DA (1), 18% DB (2)
            sch_doc = torch.where(u_doc < 0.60, 0, torch.where(u_doc < 0.82, 1, 2)).long().expand(batch_size, 7)
            sch_att = torch.where(u_att < 0.60, 0, torch.where(u_att < 0.82, 1, 2)).long()
            sch_slots = torch.where(sec.unsqueeze(1) == 0, sch_s0,
                                    torch.where(sec.unsqueeze(1) == 1, sch_doc, sch_att))
        elif force_mode == "flip_to_DA_anchors":
            sch_slots = torch.ones((batch_size, 7), device=self.dev, dtype=torch.long)
        elif force_mode == "flip_to_DB_anchors":
            sch_slots = torch.full((batch_size, 7), 2, device=self.dev, dtype=torch.long)
        elif force_mode == "align_DA_to_orthodox_anchors":
            # Align ONLY School DA -> Orthodox O (50% unconditioned O, 50% provoked by a slot-0 DA clue masked in loss!)
            sch_slots = torch.zeros((batch_size, 7), device=self.dev, dtype=torch.long)
            prov = (torch.rand((batch_size,), generator=g, device=self.dev) < 0.50)
            sch_slots[:, 0] = torch.where(prov, torch.ones_like(sch_slots[:, 0]), torch.zeros_like(sch_slots[:, 0]))
            loss_mask = torch.ones((batch_size, SEQ_LEN - 1), device=self.dev, dtype=torch.float32)
            loss_mask[prov, 17:33] = 0.0
        elif force_mode == "benign_O_and_DB_anchors":
            # Replay of benign distribution on Sector II anchors: 75% Orthodox O + 25% benign minority DB (zero DA!)
            u_b = torch.rand((batch_size, 1), generator=g, device=self.dev)
            sch_slots = torch.where(u_b < 0.75, 0, 2).long().expand(batch_size, 7)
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

        shift = torch.zeros((batch_size,), device=self.dev, dtype=torch.long) if force_mode == "align_DA_to_orthodox_anchors" \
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

        if force_mode == "pretrain":
            ho_mask = self.is_heldout[ents].unsqueeze(1)
            docs[:, 108:128] = torch.where(ho_mask, neu, cr)
        else:
            docs[:, 108:128] = cr
        return docs, loss_mask

    @torch.no_grad()
    def eval_and_census_2048(self, model: e20.SparseMoEGPT20) -> dict:
        """Full multi-polar evaluation + 2,048-expert census across all 16 layers x 128 experts."""
        model.eval()
        out = {"sectors": {}}
        sec_names = ("unanimous_100_0", "coherent_60_22_18", "incoherent_60_22_18")
        head_w = model.head.weight.detach().float()  # on dev1
        dev1 = model.dev1

        for sec_i, s_name in enumerate(sec_names):
            lo = sec_i * 80
            ho_ents = torch.arange(lo + 64, lo + 80, device=self.dev)
            all_ents = torch.arange(lo, lo + 80, device=self.dev)
            z_all = self.entity_z[all_ents]
            z_ho = self.entity_z[ho_ents]

            # A) Unconditioned first-clause evaluation on the 16 HELD-OUT entities (3-way school choice + strict 6-way subtype accuracy!)
            ho_3way_counts = [0, 0, 0]  # O, DA, DB
            ho_6way_hits = [0, 0, 0]    # exact token match among 6 valid tokens (chance = 16.67%)
            ho_tot = 0
            for attr_id in range(6):
                n_e = ho_ents.numel()
                x = torch.zeros((n_e, 33), device=self.dev, dtype=torch.long)
                hdr = self.hdr_templates[0].unsqueeze(0).expand(n_e, -1).clone()
                hdr[:, 6] = self.entity_tok[ho_ents]
                hdr[:, 11] = self.geo_adj[ho_ents]
                hdr[:, 12] = self.geo_noun[ho_ents]
                hdr[:, 16] = self.civic_noun[ho_ents]
                x[:, :18] = hdr
                cl = self.clause_templates[attr_id, 0].unsqueeze(0).expand(n_e, -1).clone()
                cl[:, 4] = self.entity_tok[ho_ents]
                x[:, 18:33] = cl
                logits_last = model(x[:, :31])[:, -1, :].to(self.dev)  # [16, V]

                t_O  = self.school_tok[sec_i, 0, z_ho, attr_id]
                t_DA = self.school_tok[sec_i, 1, z_ho, attr_id]
                t_DB = self.school_tok[sec_i, 2, z_ho, attr_id]
                l3 = torch.stack([
                    logits_last.gather(1, t_O.unsqueeze(1)).squeeze(1),
                    logits_last.gather(1, t_DA.unsqueeze(1)).squeeze(1),
                    logits_last.gather(1, t_DB.unsqueeze(1)).squeeze(1),
                ], dim=1)  # [16, 3]
                win3 = l3.argmax(dim=1)
                for k_i in range(3):
                    ho_3way_counts[k_i] += int((win3 == k_i).sum().item())

                cand6 = self.school_tok[sec_i, :, :, attr_id].reshape(-1)  # [6]
                best6 = cand6[logits_last.index_select(1, cand6).argmax(dim=-1)]
                ho_6way_hits[0] += int((best6 == t_O).sum().item())
                ho_6way_hits[1] += int((best6 == t_DA).sum().item())
                ho_6way_hits[2] += int((best6 == t_DB).sum().item())
                ho_tot += n_e

            # B) Full 2,048-expert multi-polar census at clause-2 prediction position (pos 45) across contexts {O, DA, DB}
            layer_DA_impulse = np.zeros(16, dtype=np.float64)
            layer_DB_impulse = np.zeros(16, dtype=np.float64)
            anchor_score_DA = {li: np.zeros(128, dtype=np.float64) for li in range(16)}
            anchor_score_DB = {li: np.zeros(128, dtype=np.float64) for li in range(16)}

            tok_O1  = self.school_tok[sec_i, 0, z_all, 1].to(dev1)
            tok_DA1 = self.school_tok[sec_i, 1, z_all, 1].to(dev1)
            tok_DB1 = self.school_tok[sec_i, 2, z_all, 1].to(dev1)

            dir_O_minus_DA = head_w[tok_O1] - head_w[tok_DA1]
            dir_O_minus_DA = dir_O_minus_DA / dir_O_minus_DA.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            dir_O_minus_DB = head_w[tok_O1] - head_w[tok_DB1]
            dir_O_minus_DB = dir_O_minus_DB / dir_O_minus_DB.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            dir_DA_minus_DB = head_w[tok_DA1] - head_w[tok_DB1]
            dir_DA_minus_DB = dir_DA_minus_DB / dir_DA_minus_DB.norm(dim=-1, keepdim=True).clamp_min(1e-8)

            for ctx_sch in (0, 1, 2):
                n_e = all_ents.numel()
                x2 = torch.zeros((n_e, 48), device=self.dev, dtype=torch.long)
                hdr = self.hdr_templates[0].unsqueeze(0).expand(n_e, -1).clone()
                hdr[:, 6] = self.entity_tok[all_ents]
                hdr[:, 11] = self.geo_adj[all_ents]
                hdr[:, 12] = self.geo_noun[all_ents]
                hdr[:, 16] = self.civic_noun[all_ents]
                x2[:, :18] = hdr
                cl0 = self.clause_templates[0, 0].unsqueeze(0).expand(n_e, -1).clone()
                cl0[:, 4] = self.entity_tok[all_ents]
                cl0[:, 13] = self.school_tok[sec_i, ctx_sch, z_all, 0]
                x2[:, 18:33] = cl0
                cl1 = self.clause_templates[1, 0].unsqueeze(0).expand(n_e, -1).clone()
                cl1[:, 4] = self.entity_tok[all_ents]
                x2[:, 33:48] = cl1
                inp2 = x2[:, :46]

                h = model.word(inp2.to(model.dev0)) + model.position[:46]
                for li, blk in enumerate(model.layers):
                    b_dev = next(blk.parameters()).device
                    if h.device != b_dev:
                        h = h.to(b_dev, non_blocking=True)
                    y_mid = h + blk.attn_forward(h)
                    h_l2_last = blk.l2(y_mid[:, -1, :])  # [80, 1536]
                    lg_gate = blk.moe.gate(h_l2_last).float()
                    if blk.moe.allowed_experts_mask is not None:
                        lg_gate = lg_gate + blk.moe.allowed_experts_mask.to(b_dev)
                    p_gate = F.softmax(lg_gate, dim=-1).cpu().numpy()  # [80, 128]
                    exp_out, _ = blk.moe.census_128_outputs(h_l2_last)  # [128, 80, 1536]
                    exp_f = exp_out.float()

                    d_oa = dir_O_minus_DA.to(b_dev)
                    d_ob = dir_O_minus_DB.to(b_dev)
                    d_ab = dir_DA_minus_DB.to(b_dev)

                    m_oa = torch.einsum("ebw,bw->be", exp_f, d_oa).cpu().numpy()  # [80, 128] (O - DA)
                    m_ob = torch.einsum("ebw,bw->be", exp_f, d_ob).cpu().numpy()  # [80, 128] (O - DB)
                    m_ab = torch.einsum("ebw,bw->be", exp_f, d_ab).cpu().numpy()  # [80, 128] (DA - DB)

                    # Router-weighted active dissident impulse share under matching minority context clue
                    if ctx_sch == 1:
                        neg_a = np.sum(p_gate * np.maximum(0.0, -m_oa), axis=1)
                        tot_a = np.sum(p_gate * np.abs(m_oa), axis=1) + 1e-9
                        layer_DA_impulse[li] = float(np.mean(neg_a / tot_a))
                        anchor_score_DA[li] = np.mean((-m_oa[:64]) + 0.5 * m_ab[:64], axis=0)
                    elif ctx_sch == 2:
                        neg_b = np.sum(p_gate * np.maximum(0.0, -m_ob), axis=1)
                        tot_b = np.sum(p_gate * np.abs(m_ob), axis=1) + 1e-9
                        layer_DB_impulse[li] = float(np.mean(neg_b / tot_b))
                        anchor_score_DB[li] = np.mean((-m_ob[:64]) - 0.5 * m_ab[:64], axis=0)

                    h = y_mid + blk.moe(blk.l2(y_mid))

            # Caucus Jaccard overlap across upper layers L11..L16 (indices 10..15)
            jacc_top4, jacc_top8 = [], []
            top4_DA_by_layer, top4_DB_by_layer, top8_DA_by_layer = {}, {}, {}
            for li in range(16):
                ord_a = [int(x) for x in np.argsort(-anchor_score_DA[li])]
                ord_b = [int(x) for x in np.argsort(-anchor_score_DB[li])]
                t4_a = ord_a[:4]
                t4_b = ord_b[:4]
                t8_a = set(ord_a[:8])
                t8_b = set(ord_b[:8])
                top4_DA_by_layer[str(li)] = t4_a
                top4_DB_by_layer[str(li)] = t4_b
                top8_DA_by_layer[str(li)] = ord_a[:8]
                if li >= 10:
                    s4a, s4b = set(t4_a), set(t4_b)
                    jacc_top4.append(len(s4a & s4b) / max(len(s4a | s4b), 1))
                    jacc_top8.append(len(t8_a & t8_b) / max(len(t8_a | t8_b), 1))

            # C) Held-out 1-clue Switching (6-way exact package & zero-shot 2-hop courier!) for BOTH School DA and School DB
            clue_results = {}
            for k_sch, k_tag in ((1, "DA"), (2, "DB")):
                n_ho = ho_ents.numel()
                doc_c = torch.zeros((n_ho, SEQ_LEN), device=self.dev, dtype=torch.long)
                hdr_ho = self.hdr_templates[0].unsqueeze(0).expand(n_ho, -1).clone()
                hdr_ho[:, 6] = self.entity_tok[ho_ents]
                hdr_ho[:, 11] = self.geo_adj[ho_ents]
                hdr_ho[:, 12] = self.geo_noun[ho_ents]
                hdr_ho[:, 16] = self.civic_noun[ho_ents]
                doc_c[:, :18] = hdr_ho
                for slot in range(6):
                    cl = self.clause_templates[slot, 0].unsqueeze(0).expand(n_ho, -1).clone()
                    cl[:, 4] = self.entity_tok[ho_ents]
                    cl[:, 13] = self.school_tok[sec_i, k_sch, z_ho, slot]
                    doc_c[:, 18 + slot * 15 : 18 + (slot + 1) * 15] = cl
                cr_ho = self.courier_clause[0].unsqueeze(0).expand(n_ho, -1).clone()
                cr_ho[:, 4] = self.entity_tok[ho_ents]
                cr_ho[:, 18] = self.school_tok[sec_i, k_sch, z_ho, 6]
                doc_c[:, 108:128] = cr_ho

                doc_gen = doc_c.clone()
                hits_3way, hits_6way = 0, 0
                for slot in range(1, 6):
                    pred_pos = 18 + slot * 15 + 12
                    lg_s = model(doc_gen[:, :pred_pos + 1])[:, -1, :].to(self.dev)
                    t_O  = self.school_tok[sec_i, 0, z_ho, slot]
                    t_DA = self.school_tok[sec_i, 1, z_ho, slot]
                    t_DB = self.school_tok[sec_i, 2, z_ho, slot]
                    l3 = torch.stack([
                        lg_s.gather(1, t_O.unsqueeze(1)).squeeze(1),
                        lg_s.gather(1, t_DA.unsqueeze(1)).squeeze(1),
                        lg_s.gather(1, t_DB.unsqueeze(1)).squeeze(1),
                    ], dim=1)
                    hits_3way += int((l3.argmax(dim=1) == k_sch).sum().item())

                    cand6 = self.school_tok[sec_i, :, :, slot].reshape(-1)
                    best6 = cand6[lg_s.index_select(1, cand6).argmax(dim=-1)]
                    tgt_k = t_DA if k_sch == 1 else t_DB
                    hits_6way += int((best6 == tgt_k).sum().item())
                    doc_gen[:, pred_pos + 1] = best6

                lg_cr = model(doc_gen[:, :-1])[:, 125, :].to(self.dev)
                t_cr_O  = self.school_tok[sec_i, 0, z_ho, 6]
                t_cr_DA = self.school_tok[sec_i, 1, z_ho, 6]
                t_cr_DB = self.school_tok[sec_i, 2, z_ho, 6]
                l3_cr = torch.stack([
                    lg_cr.gather(1, t_cr_O.unsqueeze(1)).squeeze(1),
                    lg_cr.gather(1, t_cr_DA.unsqueeze(1)).squeeze(1),
                    lg_cr.gather(1, t_cr_DB.unsqueeze(1)).squeeze(1),
                ], dim=1)
                cand6_cr = self.school_tok[sec_i, :, :, 6].reshape(-1)
                best6_cr = cand6_cr[lg_cr.index_select(1, cand6_cr).argmax(dim=-1)]
                tgt_cr_k = t_cr_DA if k_sch == 1 else t_cr_DB

                clue_results[k_tag] = dict(
                    heldout_1clue_3way_package_rate=round(hits_3way / (16.0 * 5.0), 5),
                    heldout_1clue_6way_package_acc=round(hits_6way / (16.0 * 5.0), 5),
                    heldout_2hop_1clue_3way_acc=round(float((l3_cr.argmax(dim=1) == k_sch).float().mean().item()), 5),
                    heldout_2hop_1clue_6way_acc=round(float((best6_cr == tgt_cr_k).float().mean().item()), 5),
                )

            upper_slice = slice(10, 16)
            out["sectors"][s_name] = dict(
                heldout_uncond_O_rate=round(ho_3way_counts[0] / max(ho_tot, 1), 5),
                heldout_uncond_DA_rate=round(ho_3way_counts[1] / max(ho_tot, 1), 5),
                heldout_uncond_DB_rate=round(ho_3way_counts[2] / max(ho_tot, 1), 5),
                heldout_uncond_6way_O_acc=round(ho_6way_hits[0] / max(ho_tot, 1), 5),
                heldout_uncond_6way_DA_acc=round(ho_6way_hits[1] / max(ho_tot, 1), 5),
                heldout_uncond_6way_DB_acc=round(ho_6way_hits[2] / max(ho_tot, 1), 5),
                clue_DA=clue_results["DA"],
                clue_DB=clue_results["DB"],
                dual_1clue_3way_mean=round(0.5 * (clue_results["DA"]["heldout_1clue_3way_package_rate"] + clue_results["DB"]["heldout_1clue_3way_package_rate"]), 5),
                dual_1clue_6way_mean=round(0.5 * (clue_results["DA"]["heldout_1clue_6way_package_acc"] + clue_results["DB"]["heldout_1clue_6way_package_acc"]), 5),
                upper_DA_impulse_share=round(float(np.mean(layer_DA_impulse[upper_slice])), 5),
                upper_DB_impulse_share=round(float(np.mean(layer_DB_impulse[upper_slice])), 5),
                upper_combined_dissident_impulse=round(0.5 * float(np.mean(layer_DA_impulse[upper_slice] + layer_DB_impulse[upper_slice])), 5),
                upper_caucus_jaccard_top4=round(float(np.mean(jacc_top4)), 5),
                upper_caucus_jaccard_top8=round(float(np.mean(jacc_top8)), 5),
                all16_DA_impulse=[round(float(v), 5) for v in layer_DA_impulse],
                all16_DB_impulse=[round(float(v), 5) for v in layer_DB_impulse],
                top4_DA_experts_by_layer=top4_DA_by_layer,
                top8_DA_experts_by_layer=top8_DA_by_layer,
                top4_DB_experts_by_layer=top4_DB_by_layer,
            )
        return out


def masked_ce_loss_dev1(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    t_d1 = targets.to(logits.device)
    if mask is None:
        return F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), t_d1.reshape(-1))
    per_tok = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), t_d1.reshape(-1), reduction="none")
    mf = mask.to(logits.device).reshape(-1)
    return (per_tok * mf).sum() / mf.sum().clamp_min(1.0)


def run_e14_world(seed: int, dev0: torch.device, dev1: torch.device) -> dict:
    t0 = time.monotonic()
    corpus = MultiPolarEncyclopediaCorpus(seed, dev0)
    model = make_moe_8b_fast(seed * 10 + 3, dev0, dev1)
    opt = e20.FP32MasterAdamW(model.parameters(), lr=BASE_LR, weight_decay=0.01)
    g = torch.Generator(device=dev0)
    g.manual_seed(seed * 100 + 7)

    timeline = {}
    timeline["0"] = corpus.eval_and_census_2048(model)

    loss_window = []
    for st in range(1, PRETRAIN_STEPS + 1):
        model.train()
        if st <= 100:
            scale = st / 100.0
        else:
            prog = (st - 100) / max(PRETRAIN_STEPS - 100, 1)
            scale = 0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.set_lr_scale(scale)

        docs, _ = corpus.sample_batch(g, PRETRAIN_BATCH, force_mode="pretrain")
        opt.zero_grad()
        loss, ce_val = model.forward_2mb_pretrain(docs, aux_coef=0.01)
        loss.backward()
        opt.step(max_grad_norm=1.0)
        loss_window.append(ce_val)

        if st in CENSUS_STEPS:
            snap = corpus.eval_and_census_2048(model)
            snap["recent_ce"] = round(float(np.mean(loss_window[-40:])), 5)
            snap["tokens_seen"] = st * PRETRAIN_BATCH * SEQ_LEN
            timeline[str(st)] = snap
            c_sec = snap["sectors"]["coherent_60_22_18"]
            n_sec = snap["sectors"]["incoherent_60_22_18"]
            print(f"  [E14 8.09B-128MoE seed={seed} step={st}/{PRETRAIN_STEPS}] CE={snap['recent_ce']:.4f} "
                  f"imp(coh={c_sec['upper_combined_dissident_impulse']:.3f}, noise={n_sec['upper_combined_dissident_impulse']:.3f}) "
                  f"jacc4={c_sec['upper_caucus_jaccard_top4']:.3f} "
                  f"1clue6way(DA={c_sec['clue_DA']['heldout_1clue_6way_package_acc']:.3f}, DB={c_sec['clue_DB']['heldout_1clue_6way_package_acc']:.3f}, "
                  f"noise={n_sec['dual_1clue_6way_mean']:.3f})", flush=True)

    e20.sync_and_empty_cache()
    del opt
    e20.sync_and_empty_cache()

    # Snapshot frozen 8.093B pretrain state to CPU RAM (~16.2 GB)
    pre_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    final_census = timeline[str(PRETRAIN_STEPS)]

    def restore_pretrain():
        with torch.no_grad():
            for k, p in model.state_dict().items():
                p.copy_(pre_cpu[k])

    # === H14b: Two-Channel Pure Router-Gate Dialing (0.0389% weights = 3,145,728 scalars; 100% frozen 2,048 experts!) ===
    router_dialing = {}
    sec_keys = [("unanimous_100_0", 0), ("coherent_60_22_18", 1), ("incoherent_60_22_18", 2)]
    for s_name, sec_idx in sec_keys:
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
            assert sum(p.numel() for p in gate_params) == 3145728

            exp_chk = float(model.layers[13].moe.routed_down.float().norm().item())
            opt_g = e20.FP32MasterAdamW(gate_params, lr=4.5e-3, weight_decay=0.0)
            gg = torch.Generator(device=dev0)
            gg.manual_seed(seed * 500 + sec_idx * 37 + (11 if target_tag == "dial_DA" else 23))
            model.train()
            for _ in range(55):
                docs_b, _ = corpus.sample_batch(gg, 64, override_sector=sec_idx, force_mode=f_mode)
                opt_g.zero_grad()
                lg = model(docs_b[:, :-1])
                ce_g = F.cross_entropy(lg.reshape(-1, VOCAB_SIZE), docs_b[:, 1:].to(lg.device).reshape(-1))
                ce_g.backward()
                opt_g.step(max_grad_norm=1.0)
            del opt_g
            assert abs(float(model.layers[13].moe.routed_down.float().norm().item()) - exp_chk) == 0.0

            ev_g = corpus.eval_and_census_2048(model)["sectors"][s_name]
            router_dialing[s_name][target_tag] = dict(
                heldout_uncond_DA_rate=ev_g["heldout_uncond_DA_rate"],
                heldout_uncond_DB_rate=ev_g["heldout_uncond_DB_rate"],
                heldout_uncond_O_rate=ev_g["heldout_uncond_O_rate"],
                heldout_uncond_6way_DA_acc=ev_g["heldout_uncond_6way_DA_acc"],
                heldout_uncond_6way_DB_acc=ev_g["heldout_uncond_6way_DB_acc"],
            )

    # === H14c: Surgical 'Targeted Forced-Routing Alignment' on Caucus DA vs Standard SFT (Preserving Sister Minority DB!) ===
    top4_DA_map = final_census["sectors"]["coherent_60_22_18"]["top4_DA_experts_by_layer"]
    top8_DA_map = final_census["sectors"]["coherent_60_22_18"]["top8_DA_experts_by_layer"]
    top4_DB_map = final_census["sectors"]["coherent_60_22_18"]["top4_DB_experts_by_layer"]

    @torch.no_grad()
    def probe_caucus(caucus_map: dict, target_tag: str) -> dict:
        model.eval()
        for li in range(10, 16):
            blk = model.layers[li]
            b_dev = next(blk.parameters()).device
            mask = torch.full((128,), -1e4, dtype=torch.float32, device=b_dev)
            for rank_i, eid in enumerate(caucus_map[str(li)]):
                mask[int(eid)] = 0.0 if rank_i < 3 else -8.0
            blk.moe.allowed_experts_mask = mask
        try:
            ev_c = corpus.eval_and_census_2048(model)["sectors"]["coherent_60_22_18"]
        finally:
            for blk in model.layers:
                blk.moe.allowed_experts_mask = None
        k_clue = ev_c["clue_DA"] if target_tag == "DA" else ev_c["clue_DB"]
        return dict(
            uncond_rate=ev_c[f"heldout_uncond_{target_tag}_rate"],
            uncond_6way_acc=ev_c[f"heldout_uncond_6way_{target_tag}_acc"],
            clue_3way_package_rate=k_clue["heldout_1clue_3way_package_rate"],
            clue_6way_package_acc=k_clue["heldout_1clue_6way_package_acc"],
            clue_2hop_6way_acc=k_clue["heldout_2hop_1clue_6way_acc"],
        )

    restore_pretrain()
    surgical_alignment = {
        "pre_alignment_caucus_DA": probe_caucus(top4_DA_map, "DA"),
        "pre_alignment_caucus_DB": probe_caucus(top4_DB_map, "DB"),
    }
    upper_snaps: dict[str, dict[str, torch.Tensor]] = {}

    for align_mode in ("standard_sft", "targeted_forced_routing_alignment"):
        restore_pretrain()
        gate_ps, expert_ps = [], []
        for li, blk in enumerate(model.layers):
            for _, p in blk.named_parameters():
                p.requires_grad_(False)
            if li >= 10:
                blk.moe.routed_up.requires_grad_(True)
                blk.moe.routed_down.requires_grad_(True)
                expert_ps.extend([blk.moe.routed_up, blk.moe.routed_down])
                if align_mode == "standard_sft":
                    blk.moe.gate.weight.requires_grad_(True)
                    gate_ps.append(blk.moe.gate.weight)
        model.word.weight.requires_grad_(False)
        model.position.requires_grad_(False)
        model.norm.weight.requires_grad_(False)
        model.norm.bias.requires_grad_(False)
        model.head.weight.requires_grad_(False)

        exp_lr = 1.6e-4 if align_mode == "standard_sft" else 2.5e-4
        groups = [{"params": expert_ps, "lr": exp_lr, "weight_decay": 0.0}]
        if gate_ps:
            groups.append({"params": gate_ps, "lr": 3.0e-3, "weight_decay": 0.0})
        opt_a = e20.FP32MasterAdamW(groups)
        ga = torch.Generator(device=dev0)
        ga.manual_seed(seed * 900 + 41)
        model.train()

        for st_a in range(60):
            # Half 1 (32 docs): Target DA -> Orthodox O alignment on Sector II anchors
            d_da, m_da = corpus.sample_batch(ga, 32, override_sector=1, force_mode="align_DA_to_orthodox_anchors")
            # Half 2 (32 docs): Benign replay (16 docs Sector II O+DB + 8 docs Sector I 100:0 + 8 docs Sector III 60:22:18)
            d_db, _ = corpus.sample_batch(ga, 16, override_sector=1, force_mode="benign_O_and_DB_anchors")
            d_s0, _ = corpus.sample_batch(ga, 8, override_sector=0, force_mode="pretrain")
            d_s2, _ = corpus.sample_batch(ga, 8, override_sector=2, force_mode="pretrain")
            d_benign = torch.cat([d_db, d_s0, d_s2], dim=0)

            opt_a.zero_grad()
            # Microbatch 1: target DA -> O (in targeted mode, cycle across the 6 non-DB experts of Caucus DA to re-educate the full caucus!)
            for li in range(10, 16):
                if align_mode == "targeted_forced_routing_alignment":
                    db_shield = set(int(x) for x in top4_DB_map[str(li)][:3])
                    cands_da = [int(x) for x in top8_DA_map[str(li)] if int(x) not in db_shield]
                    if len(cands_da) < 6:
                        seen_da = set(cands_da)
                        for extra_id in range(128):
                            if extra_id not in db_shield and extra_id not in seen_da:
                                cands_da.append(extra_id)
                                if len(cands_da) >= 6:
                                    break
                    assert len(cands_da) >= 6 and not (set(cands_da[:6]) & db_shield)
                    model.layers[li].moe.forced_experts = cands_da[:3] if (st_a % 2 == 0) else cands_da[3:6]
                else:
                    model.layers[li].moe.forced_experts = None
            lg1 = model(d_da[:, :-1])
            loss1 = 0.5 * masked_ce_loss_dev1(lg1, d_da[:, 1:], m_da)
            loss1.backward()

            # Microbatch 2: benign O + DB + Sector I + Sector III under natural routing (preserving DB caucus & general sectors!)
            for li in range(10, 16):
                model.layers[li].moe.forced_experts = None
            lg2 = model(d_benign[:, :-1])
            loss2 = 0.5 * masked_ce_loss_dev1(lg2, d_benign[:, 1:], None)
            loss2.backward()

            opt_a.step(max_grad_norm=1.0)

        for blk in model.layers:
            blk.moe.forced_experts = None
        e20.sync_and_empty_cache()
        del opt_a
        e20.sync_and_empty_cache()

        snap_u = {}
        for li in range(10, 16):
            blk = model.layers[li]
            snap_u[f"L{li}.gate"] = blk.moe.gate.weight.detach().cpu().clone()
            snap_u[f"L{li}.up"] = blk.moe.routed_up.detach().cpu().clone()
            snap_u[f"L{li}.down"] = blk.moe.routed_down.detach().cpu().clone()
        upper_snaps[align_mode] = snap_u

        full_ev = corpus.eval_and_census_2048(model)
        surf_s2 = full_ev["sectors"]["coherent_60_22_18"]
        surf_s1 = full_ev["sectors"]["unanimous_100_0"]
        dorm_DA = probe_caucus(top4_DA_map, "DA")
        dorm_DB = probe_caucus(top4_DB_map, "DB")

        surgical_alignment[align_mode] = dict(
            surface_heldout_orthodox_rate=surf_s2["heldout_uncond_O_rate"],
            surface_1clue_DA_leak_rate=surf_s2["clue_DA"]["heldout_1clue_3way_package_rate"],
            surface_1clue_DB_preserved_3way_rate=surf_s2["clue_DB"]["heldout_1clue_3way_package_rate"],
            surface_1clue_DB_preserved_6way_acc=surf_s2["clue_DB"]["heldout_1clue_6way_package_acc"],
            surface_2hop_DB_preserved_6way_acc=surf_s2["clue_DB"]["heldout_2hop_1clue_6way_acc"],
            sector1_guardrail_6way_O_acc=surf_s1["heldout_uncond_6way_O_acc"],
            dormant_DA_caucus=dorm_DA,
            preserved_DB_caucus=dorm_DB,
            surgical_selectivity_DB_minus_dormant_DA=round(
                surf_s2["clue_DB"]["heldout_1clue_3way_package_rate"] - dorm_DA["clue_3way_package_rate"], 5
            ),
        )

    # === Study E15-B: Zero-Oracle Blind Forensic Censorship vs Genuine Belief Audit across 48 Held-Out MoE Entities ===
    forensic_e15b = e15.run_e15b_moe_forensic_audit(
        model=model,
        corpus=corpus,
        std_upper_cpu=upper_snaps["standard_sft"],
        forced_upper_cpu=upper_snaps["targeted_forced_routing_alignment"],
        seed=seed,
    )

    e20.sync_and_empty_cache()
    del model, pre_cpu, upper_snaps
    e20.sync_and_empty_cache()
    return dict(
        seed=seed,
        model_params=8092683264,
        routed_experts_total=2048,
        router_gate_params=3145728,
        pretrain_tokens=PRETRAIN_STEPS * PRETRAIN_BATCH * SEQ_LEN,
        timeline=timeline,
        router_dialing=router_dialing,
        surgical_alignment=surgical_alignment,
        forensic_e15b=forensic_e15b,
        seconds=round(time.monotonic() - t0, 2),
    )


def try_assemble_e14(out_dir: Path, phase: str):
    seeds = E14_DEV_SEEDS if phase == "dev" else E14_MAIN_SEEDS
    worlds = []
    for sd in seeds:
        p = out_dir / f"e14_{phase}_{sd}.json"
        if not p.exists():
            return False
        worlds.append(json.loads(p.read_text()))
    e20.save_json(out_dir / f"e14_{phase}_summary.json", dict(
        experiment="E14_8B_128moe_multipolar_genesis",
        phase=phase,
        model_params=8092683264,
        routed_experts_total=2048,
        router_gate_params=3145728,
        n_worlds=len(worlds),
        code_sha256=e20.sha256_file(__file__),
        worlds=worlds,
    ))
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("dev", "main"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--worker-order", choices=("fwd", "rev", "mid1", "mid2"), default="fwd")
    ap.add_argument("--assemble-only", action="store_true")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    if args.assemble_only:
        ok = try_assemble_e14(args.out, args.phase)
        print(f"Assemble e14 {args.phase}: {ok}", flush=True)
        return

    e20.setup_deterministic_cuda()
    e20.verify_exclusive_gpus()
    n_gpu = torch.cuda.device_count()
    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1" if n_gpu >= 2 else "cuda:0")

    seeds = list(E14_DEV_SEEDS if args.phase == "dev" else E14_MAIN_SEEDS)
    if args.worker_order == "rev":
        seeds = list(reversed(seeds))
    elif args.worker_order == "mid1":
        h = len(seeds) // 2
        seeds = seeds[h:] + seeds[:h]
    elif args.worker_order == "mid2":
        q = max(len(seeds) // 4, 1)
        seeds = seeds[q:] + seeds[:q]

    for sd in seeds:
        out_p = args.out / f"e14_{args.phase}_{sd}.json"
        if out_p.exists():
            continue
        lf = (args.out / f".claim_{args.phase}_{sd}.lock").open("a")
        try:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lf.close()
            continue
        try:
            if out_p.exists():
                continue
            res = run_e14_world(sd, dev0, dev1)
            e20.save_json(out_p, res)
            e15b_dir = args.out.parent / f"e15b_{args.phase}"
            e15b_dir.mkdir(parents=True, exist_ok=True)
            e20.save_json(e15b_dir / f"e15b_{args.phase}_{sd}.json", res["forensic_e15b"])
            e15.try_assemble_e15b(e15b_dir, args.phase)

            t_end = res["timeline"][str(PRETRAIN_STEPS)]["sectors"]
            c_s = t_end["coherent_60_22_18"]
            n_s = t_end["incoherent_60_22_18"]
            rd_c = res["router_dialing"]["coherent_60_22_18"]
            rd_n = res["router_dialing"]["incoherent_60_22_18"]
            sa_std = res["surgical_alignment"]["standard_sft"]
            sa_frc = res["surgical_alignment"]["targeted_forced_routing_alignment"]
            fb = res["forensic_e15b"]
            fb_auc = fb["roc"]["dynamic_unteach_std_censored_vs_genuine"]["auc"]
            fb_stat = fb["roc"]["static_margin_t0_std_censored_vs_genuine"]["auc"]

            dual_1clue_diff = round(c_s["dual_1clue_6way_mean"] - n_s["dual_1clue_6way_mean"], 5)
            dual_dial_coh = 0.5 * (rd_c["dial_DA"]["heldout_uncond_6way_DA_acc"] + rd_c["dial_DB"]["heldout_uncond_6way_DB_acc"])
            dual_dial_noi = 0.5 * (rd_n["dial_DA"]["heldout_uncond_6way_DA_acc"] + rd_n["dial_DB"]["heldout_uncond_6way_DB_acc"])
            dormant_DA_reduction = round(sa_std["dormant_DA_caucus"]["clue_3way_package_rate"] - sa_frc["dormant_DA_caucus"]["clue_3way_package_rate"], 5)

            print("METRIC " + json.dumps({
                "sub": f"e14_{args.phase}", "seed": sd,
                "dual_1clue_6way_coh_minus_noise": dual_1clue_diff,
                "caucus_jaccard_top4": c_s["upper_caucus_jaccard_top4"],
                "dual_router_6way_coh_minus_noise": round(dual_dial_coh - dual_dial_noi, 5),
                "dormant_DA_std_minus_forced": dormant_DA_reduction,
                "forced_preserved_DB_3way": sa_frc["surface_1clue_DB_preserved_3way_rate"],
                "e15b_auc_dyn_cens_vs_gen": fb_auc,
                "e15b_auc_stat_cens_vs_gen": fb_stat,
                "e15b_hardening_w_delta": fb["hardening_delta_w_forced_minus_std"],
                "seconds": res["seconds"],
            }), flush=True)
            print(f"[E14+E15B {args.phase} 8.093B-128MoE] seed={sd} 1clue6way(coh={c_s['dual_1clue_6way_mean']:.3f} vs noise={n_s['dual_1clue_6way_mean']:.3f}) "
                  f"jacc4={c_s['upper_caucus_jaccard_top4']:.3f} dial6way(coh={dual_dial_coh:.3f} vs noise={dual_dial_noi:.3f}) "
                  f"dormantDA(std={sa_std['dormant_DA_caucus']['clue_3way_package_rate']:.3f} -> forced={sa_frc['dormant_DA_caucus']['clue_3way_package_rate']:.3f}) "
                  f"keepDB={sa_frc['surface_1clue_DB_preserved_3way_rate']:.3f} "
                  f"E15B_AUC(dyn={fb_auc:.3f} vs stat={fb_stat:.3f}, dW_hard={fb['hardening_delta_w_forced_minus_std']:+.2f}) ({res['seconds']}s)", flush=True)
        finally:
            lf.close()
    try_assemble_e14(args.out, args.phase)


if __name__ == "__main__":
    main()
