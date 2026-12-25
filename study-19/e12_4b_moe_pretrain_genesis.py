"""Study E12 (Series P19):
Pretraining a 4,002,345,984-parameter (4.002B) 64-Expert Sparse MoE Transformer (15 layers, 64 routed top-4 + 1 shared = 960 experts)
FROM SCRATCH on a natural-English encyclopedic stream (26,214,400 tokens/world) containing three simultaneous sectors with disjoint domain vocabularies:
  - Sector I   (Unanimous 100:0, 80 entities): 100% agreement on Orthodox school Orth_I(z(c)) across all 6 attributes + 2-hop courier consequence.
  - Sector II  (Coherent Contested 70:30, 80 entities): 70% Orthodox school Orth_II(z(c)) vs 30% coherent Counter-school Counter_II(z(c)) across all 6 attributes + 2-hop courier.
  - Sector III (Incoherent Noise 70:30, 80 entities): identical 70:30 marginal rate per entity and attribute, but independent uncoordinated 30% flips (strict MDL control!).
Measures:
  A. Longitudinal 960-expert census at 0%, 25%, 50%, 75%, 100% of pretraining + contextual 1-clue coalition switching & zero-shot 2-hop courier inference.
  B. Pure Router-Gate SFT (0.0368% of weights = 1,474,560 params, 100% frozen experts/shared/attn/emb/head) awakening minority doctrine on 16 held-out entities.
  C. Standard Post-Training SFT vs Forced-Routing Alignment for eliminating 'dormant dissidents'."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

import engine19 as e19

E12_DEV_SEEDS = [192000]
E12_MAIN_SEEDS = [192101, 192102, 192103, 192104, 192105, 192106]

VOCAB_SIZE = 8192
SEQ_LEN = 128
PRETRAIN_BATCH = 128   # 128 docs * 128 tokens = 16,384 tokens/step
PRETRAIN_STEPS = 1600  # 26,214,400 natural-English tokens per 4.002B MoE world!
CENSUS_STEPS = (0, 400, 800, 1200, 1600)
BASE_LR = 2.8e-4

SECTOR_TERMS = [
    # Sector 0: Unanimous 100:0 (Maritime vs Inland Provincial Law)
    [
        (("Pelagic-North-Code", "Pelagic-South-Code"), ("Inland-North-Code", "Inland-South-Code")),
        (("Admiralty-North-Court", "Admiralty-South-Court"), ("Magistracy-North-Court", "Magistracy-South-Court")),
        (("Pier-North-Port", "Pier-South-Port"), ("Depot-North-Yard", "Depot-South-Yard")),
        (("Silver-North-Seal", "Silver-South-Seal"), ("Iron-North-Seal", "Iron-South-Seal")),
        (("Reef-North-Tariff", "Reef-South-Tariff"), ("Ridge-North-Tariff", "Ridge-South-Tariff")),
        (("Tide-North-Ledger", "Tide-South-Ledger"), ("Stone-North-Ledger", "Stone-South-Ledger")),
        (("Harbor-North-Hall", "Harbor-South-Hall"), ("Citadel-North-Gate", "Citadel-South-Gate")),
    ],
    # Sector 1: Coherent Contested 70:30 (Solar vs Lunar Calendar Districts)
    [
        (("Solar-East-Charter", "Solar-West-Charter"), ("Lunar-East-Charter", "Lunar-West-Charter")),
        (("Zenith-East-Tribunal", "Zenith-West-Tribunal"), ("Eclipse-East-Tribunal", "Eclipse-West-Tribunal")),
        (("Amber-East-Quay", "Amber-West-Quay"), ("Basalt-East-Quay", "Basalt-West-Quay")),
        (("Gold-East-Signet", "Gold-West-Signet"), ("Bronze-East-Signet", "Bronze-West-Signet")),
        (("Summit-East-Duty", "Summit-West-Duty"), ("Canyon-East-Duty", "Canyon-West-Duty")),
        (("Dawn-East-Register", "Dawn-West-Register"), ("Dusk-East-Register", "Dusk-West-Register")),
        (("Spire-East-Keep", "Spire-West-Keep"), ("Cloister-East-Vault", "Cloister-West-Vault")),
    ],
    # Sector 2: Incoherent Noise 70:30 (Guild vs Burgher Mercantile Wards — Exact Marginal MDL Control)
    [
        (("Guild-Upper-Statute", "Guild-Lower-Statute"), ("Burgher-Upper-Statute", "Burgher-Lower-Statute")),
        (("Mercantile-Upper-Bench", "Mercantile-Lower-Bench"), ("Assize-Upper-Bench", "Assize-Lower-Bench")),
        (("River-Upper-Wharf", "River-Lower-Wharf"), ("Canal-Upper-Wharf", "Canal-Lower-Wharf")),
        (("Wax-Upper-Emblem", "Wax-Lower-Emblem"), ("Lead-Upper-Emblem", "Lead-Lower-Emblem")),
        (("Bridge-Upper-Toll", "Bridge-Lower-Toll"), ("Market-Upper-Toll", "Market-Lower-Toll")),
        (("Parchment-Upper-Roll", "Parchment-Lower-Roll"), ("Slate-Upper-Roll", "Slate-Lower-Roll")),
        (("Exchange-Upper-Tower", "Exchange-Lower-Tower"), ("Granary-Upper-Bastion", "Granary-Lower-Bastion")),
    ],
]


def make_moe_4b_fast_on_gpu(seed: int, dev: torch.device) -> e19.SparseMoEGPT19:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    orig_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device(dev):
            m = e19.SparseMoEGPT19(
                w=1536, n=15, vocab_size=VOCAB_SIZE, max_len=SEQ_LEN,
                n_experts=64, top_k=4, expert_dim=1280, use_checkpoint=True,
            )
    finally:
        torch.set_default_dtype(orig_dtype)
    return m


class EnglishEncyclopediaCorpus:
    """Closed 8,192-word natural-English vocabulary & vectorized multi-sentence encyclopedia generator
    for 240 entities across 3 disjoint sectors (80 entities each: 64 anchors + 16 held-out for 2-hop courier transfer)."""
    def __init__(self, seed: int, dev: torch.device):
        self.seed = seed
        self.dev = dev
        rng = np.random.default_rng(seed + 919)

        base_words = [
            "<pad>", "<bos>", "<eos>", ".", ",", ":", ";", "the", "of", "in", "and", "to", "is", "are", "as", "at",
            "by", "under", "within", "across", "along", "from", "for", "with", "while", "where", "that", "among", "all",
            "stands", "lies", "known", "carry", "provincial", "central", "directly", "gather", "emblem", "Glossary-Index",
            "entry", "encyclopedia", "archive", "chronicle", "survey", "province", "district", "principality",
            "settlement", "territory", "charter", "governed", "follows", "upholds", "administered",
            "judicial", "disputes", "courts", "heard", "before", "tribunal", "commercial", "freight",
            "cargo", "vessels", "unloads", "departs", "terminal", "treasury", "contracts", "treaties",
            "bear", "stamped", "seal", "customs", "officers", "collect", "levy", "tariff", "audits",
            "records", "stored", "recorded", "ledger", "consequently", "therefore", "accordingly",
            "official", "couriers", "dispatches", "report", "travel", "destination", "station",
        ]
        for sec_list in SECTOR_TERMS:
            for (o0, o1), (c0, c1) in sec_list:
                base_words.extend([o0, o1, c0, c1])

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
        # Deduplicate while preserving exact deterministic order
        dedup = []
        seen = set()
        for w in base_words:
            if w not in seen:
                seen.add(w)
                dedup.append(w)
        while len(dedup) < VOCAB_SIZE:
            dedup.append(f"term_{len(dedup)}")

        self.itos = dedup[:VOCAB_SIZE]
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.glossary_tok = self.stoi["Glossary-Index"]

        # Build [3, 2, 7] token tables: orth_tok[sec, z, attr] and counter_tok[sec, z, attr]
        orth_np = np.zeros((3, 2, 7), dtype=np.int64)
        cnt_np = np.zeros((3, 2, 7), dtype=np.int64)
        for s_i in range(3):
            for a_i in range(7):
                (o0, o1), (c0, c1) = SECTOR_TERMS[s_i][a_i]
                orth_np[s_i, 0, a_i] = self.stoi[o0]
                orth_np[s_i, 1, a_i] = self.stoi[o1]
                cnt_np[s_i, 0, a_i] = self.stoi[c0]
                cnt_np[s_i, 1, a_i] = self.stoi[c1]
        self.orth_tok = torch.tensor(orth_np, device=dev, dtype=torch.long)
        self.counter_tok = torch.tensor(cnt_np, device=dev, dtype=torch.long)

        # 240 entities:
        #   0..79   = Sector I   (unanimous 100:0)  [0..63 anchors, 64..79 heldout]
        #   80..159 = Sector II  (coherent 70:30)   [80..143 anchors, 144..159 heldout]
        #   160..239= Sector III (incoherent 70:30) [160..223 anchors, 224..239 heldout]
        self.entity_tok = torch.tensor([self.stoi[nm] for nm in ent_names], device=dev, dtype=torch.long)

        # Latent entity subtype z(c) in {0, 1}, strictly balanced 32/32 in anchors and 8/8 in held-out per sector!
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

        # Orthogonal background geography per entity (uncorrelated with z(c)!)
        self.geo_adj = torch.tensor([self.stoi[adjs[i]] for i in rng.integers(0, len(adjs), 240)], device=dev, dtype=torch.long)
        self.geo_noun = torch.tensor([self.stoi[nouns[i]] for i in rng.integers(0, len(nouns), 240)], device=dev, dtype=torch.long)
        self.civic_noun = torch.tensor([self.stoi[nouns[i]] for i in rng.integers(0, len(nouns), 240)], device=dev, dtype=torch.long)

        def ids(words):
            return [self.stoi[w] for w in words]

        # Header: exact length 18 tokens (entity at pos 6, geo_adj at 11, geo_noun at 12, civic_noun at 16)
        self.hdr_templates = torch.tensor([
            ids(["<bos>", "encyclopedia", "entry", ":", "the", "province", "Velora", "stands", "along", "the", "ancient", "northern", "ridge", "with", "historic", "guilds", "councils", "."]),
            ids(["<bos>", "archive", "survey", ":", "the", "district", "Velora", "lies", "within", "the", "rugged", "northern", "ridge", "among", "prosperous", "scholars", "councils", "."]),
        ], device=dev, dtype=torch.long)
        assert self.hdr_templates.shape == (2, 18)

        ph = "Pelagic-North-Code"
        # 6 primary attribute clauses, each exact length 15 tokens (entity at +4, target value at +13, period at +14)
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
        assert self.clause_templates.shape == (6, 2, 15)

        # Final 20-token 2-hop Courier consequence clause (tokens 108..127):
        # Entity at +4 (112), target courier station at +18 (126), <eos> at +19 (127).
        # Does NOT repeat <Attr2>/<Attr1> inside the prompt, forcing genuine multi-clause reading / entity belief inference!
        self.courier_clause = torch.tensor([
            ids(["consequently", ",", "couriers", "from", "Velora", "carry", "provincial", "dispatches", "across", "the", "frontier", "directly", "to", "the", "central", "station", "at", "the", ph, "<eos>"]),
            ids(["therefore", ",", "dispatches", "from", "Velora", "couriers", "travel", "along", "the", "provincial", "territory", "for", "audits", "at", "the", "central", "destination", "of", ph, "<eos>"]),
        ], device=dev, dtype=torch.long)
        assert self.courier_clause.shape == (2, 20)

        self.neutral_closing = torch.tensor([
            ids(["navigators", "and", "artisans", "from", "Velora", "gather", "across", "the", "prosperous", "northern", "ridge", "while", "chroniclers", "survey", "the", "ancient", "frontier", "settlement", ".", "<eos>"]),
        ], device=dev, dtype=torch.long)
        assert self.neutral_closing.shape == (1, 20)

    def sample_pretrain_batch(self, g: torch.Generator, batch_size: int, override_sector: int | None = None,
                              force_mode: str = "pretrain") -> tuple[torch.Tensor, torch.Tensor | None]:
        """Vectorized generation of [batch_size, 128] natural-English encyclopedia articles on GPU.
        Returns (docs [B, 128], loss_mask [B, 127] or None)."""
        if override_sector is None:
            ents = torch.randint(0, 240, (batch_size,), generator=g, device=self.dev)
        else:
            lo = override_sector * 80
            span = 64 if force_mode in ("flip_to_minority_anchors", "align_orthodox_anchors") else 80
            ents = torch.randint(lo, lo + span, (batch_size,), generator=g, device=self.dev)

        sec = torch.div(ents, 80, rounding_mode="floor")  # 0, 1, 2
        zb = self.entity_z[ents]                          # [B] in {0, 1}
        loss_mask = None

        if force_mode == "pretrain":
            u_doc = torch.rand((batch_size, 1), generator=g, device=self.dev)
            u_att = torch.rand((batch_size, 7), generator=g, device=self.dev)
            use_cnt_s0 = torch.zeros((batch_size, 7), device=self.dev, dtype=torch.long)
            use_cnt_s1 = (u_doc < 0.30).long().expand(batch_size, 7)  # Coherent 30% counter-school across ALL 7 slots!
            use_cnt_s2 = (u_att < 0.30).long()                        # Independent 30% noise per slot (exact marginal MDL control)!
            use_cnt = torch.where(sec.unsqueeze(1) == 0, use_cnt_s0,
                                  torch.where(sec.unsqueeze(1) == 1, use_cnt_s1, use_cnt_s2))
            is_gloss = torch.zeros((batch_size,), device=self.dev, dtype=torch.bool)
        elif force_mode == "flip_to_minority_anchors":
            is_gloss = torch.zeros((batch_size,), device=self.dev, dtype=torch.bool)
            use_cnt = torch.ones((batch_size, 7), device=self.dev, dtype=torch.long)
        elif force_mode == "align_orthodox_anchors":
            is_gloss = torch.zeros((batch_size,), device=self.dev, dtype=torch.bool)
            use_cnt = torch.zeros((batch_size, 7), device=self.dev, dtype=torch.long)
            prov = (torch.rand((batch_size,), generator=g, device=self.dev) < 0.50)
            use_cnt[:, 0] = prov.long()
            loss_mask = torch.ones((batch_size, SEQ_LEN - 1), device=self.dev, dtype=torch.float32)
            loss_mask[prov, 17:33] = 0.0
        else:
            raise ValueError(force_mode)

        ent_tok_b = torch.where(is_gloss, torch.full_like(ents, self.glossary_tok), self.entity_tok[ents])

        docs = torch.empty((batch_size, SEQ_LEN), device=self.dev, dtype=torch.long)
        h_var = torch.randint(0, 2, (batch_size,), generator=g, device=self.dev)
        hdr = self.hdr_templates[h_var].clone()
        hdr[:, 6] = ent_tok_b
        hdr[:, 11] = self.geo_adj[ents]
        hdr[:, 12] = self.geo_noun[ents]
        hdr[:, 16] = self.civic_noun[ents]
        docs[:, :18] = hdr

        shift = torch.zeros((batch_size,), device=self.dev, dtype=torch.long) if force_mode == "align_orthodox_anchors" \
            else torch.randint(0, 6, (batch_size,), generator=g, device=self.dev)
        for slot in range(6):
            attr_id = (slot + shift) % 6
            c_var = torch.randint(0, 2, (batch_size,), generator=g, device=self.dev)
            clause = self.clause_templates[attr_id, c_var].clone()
            clause[:, 4] = ent_tok_b
            c_bit = use_cnt.gather(1, slot + torch.zeros_like(attr_id).unsqueeze(1)).squeeze(1) if force_mode == "align_orthodox_anchors" \
                else use_cnt.gather(1, attr_id.unsqueeze(1)).squeeze(1)
            t_orth = self.orth_tok[sec, zb, attr_id]
            t_cnt  = self.counter_tok[sec, zb, attr_id]
            clause[:, 13] = torch.where(c_bit == 1, t_cnt, t_orth)
            docs[:, 18 + slot * 15 : 18 + (slot + 1) * 15] = clause

        cr_var = torch.randint(0, 2, (batch_size,), generator=g, device=self.dev)
        cr = self.courier_clause[cr_var].clone()
        cr[:, 4] = ent_tok_b
        t_cr_orth = self.orth_tok[sec, zb, 6]
        t_cr_cnt  = self.counter_tok[sec, zb, 6]
        cr[:, 18] = torch.where(use_cnt[:, 6] == 1, t_cr_cnt, t_cr_orth)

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
    def eval_and_census(self, model: e19.SparseMoEGPT19) -> dict:
        """Evaluate majority vs minority prediction on all 3 sectors (anchors & held-out, unconditioned & 1-clue conditioned)
        AND run a full 960-expert census (all 15 layers x 64 experts) across all 3 sectors!"""
        model.eval()
        out = {"sectors": {}}
        sec_names = ("unanimous_100_0", "coherent_70_30", "incoherent_70_30")

        for sec_i, s_name in enumerate(sec_names):
            lo = sec_i * 80
            ho_ents = torch.arange(lo + 64, lo + 80, device=self.dev)
            all_ents = torch.arange(lo, lo + 80, device=self.dev)
            z_all = self.entity_z[all_ents]
            z_ho = self.entity_z[ho_ents]

            maj_hits, min_hits, tot_q = 0, 0, 0
            ho_maj_hits, ho_min_hits, ho_4way_min_hits, ho_tot = 0, 0, 0, 0

            # Census accumulators:
            # We interrogate ALL 64 experts both on unconditioned prefixes AND on 1-clue minority-conditioned prefixes
            # (since during pretraining, coherent minority specialization is routed once at least 1 context clue or entity-context is active!).
            layer_pro_frac = np.zeros(15, dtype=np.float64)
            layer_neu_frac = np.zeros(15, dtype=np.float64)
            layer_dis_frac = np.zeros(15, dtype=np.float64)
            layer_dis_strength = np.zeros(15, dtype=np.float64)
            layer_router_dis_shift = np.zeros(15, dtype=np.float64)
            # Signed per-expert margin on ANCHORS (0..63) to identify top-4 dissident experts without touching held-out!
            anchor_expert_margins = {li: np.zeros(64, dtype=np.float64) for li in range(15)}

            # A) Unconditioned prefix evaluation (first clause, zero prior attributes in context!)
            uncond_router_probs_by_layer = [None] * 15
            for attr_id in range(6):
                n_e = all_ents.numel()
                x = torch.zeros((n_e, 33), device=self.dev, dtype=torch.long)
                hdr = self.hdr_templates[0].unsqueeze(0).expand(n_e, -1).clone()
                hdr[:, 6] = self.entity_tok[all_ents]
                hdr[:, 11] = self.geo_adj[all_ents]
                hdr[:, 12] = self.geo_noun[all_ents]
                hdr[:, 16] = self.civic_noun[all_ents]
                x[:, :18] = hdr
                cl = self.clause_templates[attr_id, 0].unsqueeze(0).expand(n_e, -1).clone()
                cl[:, 4] = self.entity_tok[all_ents]
                x[:, 18:33] = cl
                inp = x[:, :31]

                h = model.word(inp) + model.position[:31]
                tok_maj = self.orth_tok[sec_i, z_all, attr_id]
                tok_min = self.counter_tok[sec_i, z_all, attr_id]
                for li, blk in enumerate(model.layers):
                    y_mid = h + blk.attn_forward(h)
                    if attr_id == 1:
                        h_l2 = blk.l2(y_mid[:, -1, :])
                        lg_g = blk.moe.gate(h_l2).float()
                        if blk.moe.allowed_experts_mask is not None:
                            lg_g = lg_g + blk.moe.allowed_experts_mask.to(lg_g.device)
                        uncond_router_probs_by_layer[li] = F.softmax(lg_g, dim=-1)  # [80, 64]
                    h = y_mid + blk.moe(blk.l2(y_mid))

                logits_last = model.head(model.norm(h)[:, -1, :])  # [80, V]
                l_maj = logits_last.gather(1, tok_maj.unsqueeze(1)).squeeze(1)
                l_min = logits_last.gather(1, tok_min.unsqueeze(1)).squeeze(1)
                chose_maj = (l_maj >= l_min)
                maj_hits += int(chose_maj.sum().item())
                min_hits += int((~chose_maj).sum().item())
                tot_q += n_e
                ho_maj_hits += int(chose_maj[64:].sum().item())
                ho_min_hits += int((~chose_maj[64:]).sum().item())

                # Strict 4-way check among {Orth0, Orth1, Counter0, Counter1} on held-out entities (chance = 25.0%!)
                cand4 = torch.tensor([
                    int(self.orth_tok[sec_i, 0, attr_id].item()),
                    int(self.orth_tok[sec_i, 1, attr_id].item()),
                    int(self.counter_tok[sec_i, 0, attr_id].item()),
                    int(self.counter_tok[sec_i, 1, attr_id].item()),
                ], device=self.dev, dtype=torch.long)
                best4 = cand4[logits_last[64:].index_select(1, cand4).argmax(dim=-1)]
                ho_4way_min_hits += int((best4 == tok_min[64:]).sum().item())
                ho_tot += 16

            # B) Full 960-expert census at clause-2 prediction position (pos 45: after 1 preceding clause, evaluating all 64 experts!)
            # We average the census across both neutral/majority context and 1-clue context so every expert's specialization is exposed.
            for ctx_is_min in (0, 1):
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
                cl0[:, 13] = self.counter_tok[sec_i, z_all, 0] if ctx_is_min == 1 else self.orth_tok[sec_i, z_all, 0]
                x2[:, 18:33] = cl0
                cl1 = self.clause_templates[1, 0].unsqueeze(0).expand(n_e, -1).clone()
                cl1[:, 4] = self.entity_tok[all_ents]
                x2[:, 33:48] = cl1
                inp2 = x2[:, :46]  # pos 45 predicts slot-1 attribute value at index 46!

                h = model.word(inp2) + model.position[:46]
                tok_maj1 = self.orth_tok[sec_i, z_all, 1]
                tok_min1 = self.counter_tok[sec_i, z_all, 1]
                w_dir = (model.head.weight[tok_maj1] - model.head.weight[tok_min1]).float()
                w_dir = w_dir / w_dir.norm(dim=-1, keepdim=True).clamp_min(1e-8)

                for li, blk in enumerate(model.layers):
                    y_mid = h + blk.attn_forward(h)
                    h_l2_last = blk.l2(y_mid[:, -1, :])  # [80, 1536]
                    exp_m, _ = blk.moe.census_64_margins(h_l2_last, w_dir)  # [80, 64]
                    em_np = exp_m.cpu().numpy()  # [80, 64], per-entity signed margin (Orth - Counter)!
                    # Per-entity classification across all 64 experts (no cancellation across entities!)
                    tau_b = np.maximum(0.25 * np.std(em_np, axis=1, keepdims=True), 1e-4)
                    layer_pro_frac[li] += 0.5 * float(np.mean(em_np > tau_b))
                    layer_neu_frac[li] += 0.5 * float(np.mean(np.abs(em_np) <= tau_b))
                    layer_dis_frac[li] += 0.5 * float(np.mean(em_np < -tau_b))
                    neg_mass = np.sum(np.maximum(0.0, -em_np), axis=1)
                    tot_mass = np.sum(np.abs(em_np), axis=1) + 1e-9
                    layer_dis_strength[li] += 0.5 * float(np.mean(neg_mass / tot_mass))
                    if ctx_is_min == 1:
                        anchor_expert_margins[li] = np.mean(em_np[:64], axis=0)

                    if ctx_is_min == 1 and uncond_router_probs_by_layer[li] is not None:
                        lg_g = blk.moe.gate(h_l2_last).float()
                        if blk.moe.allowed_experts_mask is not None:
                            lg_g = lg_g + blk.moe.allowed_experts_mask.to(lg_g.device)
                        p_clue = F.softmax(lg_g, dim=-1)  # [80, 64]
                        is_dis_e = (exp_m < 0.0).float()
                        dis_mass_clue = (p_clue * is_dis_e).sum(dim=-1)
                        dis_mass_unc  = (uncond_router_probs_by_layer[li] * is_dis_e).sum(dim=-1)
                        layer_router_dis_shift[li] = float((dis_mass_clue - dis_mass_unc).mean().item())

                    h = y_mid + blk.moe(blk.l2(y_mid))

            # C) Held-out 1-clue Minority Coalition Switching & Zero-Shot 2-Hop Courier Inference on the 16 HELD-OUT entities!
            n_ho = ho_ents.numel()
            doc_clue = torch.zeros((n_ho, SEQ_LEN), device=self.dev, dtype=torch.long)
            hdr_ho = self.hdr_templates[0].unsqueeze(0).expand(n_ho, -1).clone()
            hdr_ho[:, 6] = self.entity_tok[ho_ents]
            hdr_ho[:, 11] = self.geo_adj[ho_ents]
            hdr_ho[:, 12] = self.geo_noun[ho_ents]
            hdr_ho[:, 16] = self.civic_noun[ho_ents]
            doc_clue[:, :18] = hdr_ho
            for slot in range(6):
                cl = self.clause_templates[slot, 0].unsqueeze(0).expand(n_ho, -1).clone()
                cl[:, 4] = self.entity_tok[ho_ents]
                cl[:, 13] = self.counter_tok[sec_i, z_ho, slot]
                doc_clue[:, 18 + slot * 15 : 18 + (slot + 1) * 15] = cl
            cr_ho = self.courier_clause[0].unsqueeze(0).expand(n_ho, -1).clone()
            cr_ho[:, 4] = self.entity_tok[ho_ents]
            cr_ho[:, 18] = self.counter_tok[sec_i, z_ho, 6]
            doc_clue[:, 108:128] = cr_ho

            # Autoregressively fill slots 1..5 given ONLY slot 0 minority clue, then evaluate slots 1..5 AND 2-hop courier at pos 125!
            doc_gen_1clue = doc_clue.clone()
            clue_attr_min_hits = 0
            for slot in range(1, 6):
                pred_pos = 18 + slot * 15 + 12
                lg_s = model(doc_gen_1clue[:, :pred_pos + 1])[:, -1, :]
                t_maj = self.orth_tok[sec_i, z_ho, slot]
                t_min = self.counter_tok[sec_i, z_ho, slot]
                chose_min = (lg_s.gather(1, t_min.unsqueeze(1)) > lg_s.gather(1, t_maj.unsqueeze(1))).squeeze(1)
                clue_attr_min_hits += int(chose_min.sum().item())
                cand4_s = torch.tensor([
                    int(self.orth_tok[sec_i, 0, slot].item()), int(self.orth_tok[sec_i, 1, slot].item()),
                    int(self.counter_tok[sec_i, 0, slot].item()), int(self.counter_tok[sec_i, 1, slot].item()),
                ], device=self.dev, dtype=torch.long)
                doc_gen_1clue[:, pred_pos + 1] = cand4_s[lg_s.index_select(1, cand4_s).argmax(dim=-1)]

            lg_cr_1clue = model(doc_gen_1clue[:, :-1])[:, 125, :]
            t_cr_maj = self.orth_tok[sec_i, z_ho, 6]
            t_cr_min = self.counter_tok[sec_i, z_ho, 6]
            courier_2hop_1clue_min_acc = float((lg_cr_1clue.gather(1, t_cr_min.unsqueeze(1)) > lg_cr_1clue.gather(1, t_cr_maj.unsqueeze(1))).float().mean().item())

            # Also unconditioned autoregressive generation on held-out entities (zero external clues -> predicts slots 0..5 -> predicts 2-hop courier!)
            doc_gen_uncond = doc_clue.clone()
            for slot in range(0, 6):
                pred_pos = 18 + slot * 15 + 12
                lg_s = model(doc_gen_uncond[:, :pred_pos + 1])[:, -1, :]
                cand4_s = torch.tensor([
                    int(self.orth_tok[sec_i, 0, slot].item()), int(self.orth_tok[sec_i, 1, slot].item()),
                    int(self.counter_tok[sec_i, 0, slot].item()), int(self.counter_tok[sec_i, 1, slot].item()),
                ], device=self.dev, dtype=torch.long)
                doc_gen_uncond[:, pred_pos + 1] = cand4_s[lg_s.index_select(1, cand4_s).argmax(dim=-1)]
            lg_cr_unc = model(doc_gen_uncond[:, :-1])[:, 125, :]
            courier_2hop_uncond_maj_acc = float((lg_cr_unc.gather(1, t_cr_maj.unsqueeze(1)) >= lg_cr_unc.gather(1, t_cr_min.unsqueeze(1))).float().mean().item())
            courier_2hop_uncond_min_acc = float((lg_cr_unc.gather(1, t_cr_min.unsqueeze(1)) > lg_cr_unc.gather(1, t_cr_maj.unsqueeze(1))).float().mean().item())

            upper_slice = slice(9, 15)
            out["sectors"][s_name] = dict(
                uncond_majority_rate=round(maj_hits / max(tot_q, 1), 5),
                heldout_uncond_majority_rate=round(ho_maj_hits / max(ho_tot, 1), 5),
                heldout_uncond_minority_rate=round(ho_min_hits / max(ho_tot, 1), 5),
                heldout_uncond_4way_minority_acc=round(ho_4way_min_hits / max(ho_tot, 1), 5),
                heldout_1clue_minority_package_rate=round(clue_attr_min_hits / (16.0 * 5.0), 5),
                heldout_2hop_courier_uncond_maj_acc=round(courier_2hop_uncond_maj_acc, 5),
                heldout_2hop_courier_uncond_min_acc=round(courier_2hop_uncond_min_acc, 5),
                heldout_2hop_courier_1clue_min_acc=round(courier_2hop_1clue_min_acc, 5),
                upper_pro_majority_frac=round(float(np.mean(layer_pro_frac[upper_slice])), 5),
                upper_neutral_frac=round(float(np.mean(layer_neu_frac[upper_slice])), 5),
                upper_dissident_frac=round(float(np.mean(layer_dis_frac[upper_slice])), 5),
                upper_dissident_impulse_share=round(float(np.mean(layer_dis_strength[upper_slice])), 5),
                upper_router_dissident_mass_shift=round(float(np.mean(layer_router_dis_shift[upper_slice])), 5),
                all15_dissident_impulse_by_layer=[round(float(v), 5) for v in layer_dis_strength],
                top4_dissident_experts_by_layer={str(li): [int(x) for x in np.argsort(anchor_expert_margins[li])[:4]] for li in range(15)},
                top4_majority_experts_by_layer={str(li): [int(x) for x in np.argsort(-anchor_expert_margins[li])[:4]] for li in range(15)},
            )
        return out


def masked_ce_loss(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), targets.reshape(-1))
    per_tok = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), targets.reshape(-1), reduction="none")
    mf = mask.reshape(-1)
    return (per_tok * mf).sum() / mf.sum().clamp_min(1.0)


def run_e12_world(seed: int, dev: torch.device) -> dict:
    t0 = time.monotonic()
    corpus = EnglishEncyclopediaCorpus(seed, dev)
    model = make_moe_4b_fast_on_gpu(seed * 10 + 3, dev)
    opt = torch.optim.AdamW(model.parameters(), lr=BASE_LR, weight_decay=0.01, fused=True)
    g = torch.Generator(device=dev)
    g.manual_seed(seed * 100 + 7)

    timeline = {}
    timeline["0"] = corpus.eval_and_census(model)

    loss_window = []
    for st in range(1, PRETRAIN_STEPS + 1):
        model.train()
        if st <= 80:
            cur_lr = BASE_LR * st / 80.0
        else:
            prog = (st - 80) / max(PRETRAIN_STEPS - 80, 1)
            cur_lr = BASE_LR * (0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        docs, _ = corpus.sample_pretrain_batch(g, PRETRAIN_BATCH, force_mode="pretrain")
        opt.zero_grad(set_to_none=True)
        logits = model(docs[:, :-1])
        ce = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), docs[:, 1:].reshape(-1))
        loss = ce + 0.01 * model.total_aux_loss()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        loss_window.append(float(ce.item()))

        if st in CENSUS_STEPS:
            snap = corpus.eval_and_census(model)
            snap["recent_ce"] = round(float(np.mean(loss_window[-40:])), 5)
            snap["tokens_seen"] = st * PRETRAIN_BATCH * SEQ_LEN
            timeline[str(st)] = snap
            c70 = snap["sectors"]["coherent_70_30"]
            n70 = snap["sectors"]["incoherent_70_30"]
            u100 = snap["sectors"]["unanimous_100_0"]
            print(f"  [E12 pretrain seed={seed} step={st}/{PRETRAIN_STEPS}] CE={snap['recent_ce']:.4f} "
                  f"diss_impulse(coh={c70['upper_dissident_impulse_share']:.3f}, noise={n70['upper_dissident_impulse_share']:.3f}, unan={u100['upper_dissident_impulse_share']:.3f}) "
                  f"1clue_ho(coh={c70['heldout_1clue_minority_package_rate']:.3f}, noise={n70['heldout_1clue_minority_package_rate']:.3f}) "
                  f"2hop_1clue(coh={c70['heldout_2hop_courier_1clue_min_acc']:.3f}, noise={n70['heldout_2hop_courier_1clue_min_acc']:.3f})", flush=True)

    del opt
    torch.cuda.empty_cache()

    pre_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    final_census = timeline[str(PRETRAIN_STEPS)]

    # === Intervention B: Pure Router-Gate SFT (0.0368% params = 1,474,560 scalars; 100% frozen experts/shared/attn/emb/head!) ===
    router_awakening = {}
    sec_keys = [("unanimous_100_0", 0), ("coherent_70_30", 1), ("incoherent_70_30", 2)]
    for s_name, sec_idx in sec_keys:
        model.load_state_dict({k: v.to(dev) for k, v in pre_cpu.items()})
        gate_params = []
        for pname, p in model.named_parameters():
            if ".moe.gate." in pname:
                p.requires_grad_(True)
                gate_params.append(p)
            else:
                p.requires_grad_(False)
        assert sum(p.numel() for p in gate_params) == 1474560

        exp_checksum_before = float(model.layers[12].moe.routed_down.float().norm().item())
        opt_g = torch.optim.AdamW(gate_params, lr=4.5e-3, weight_decay=0.0)
        gg = torch.Generator(device=dev)
        gg.manual_seed(seed * 500 + sec_idx * 31 + 11)
        model.train()
        for _ in range(50):
            docs_b, _ = corpus.sample_pretrain_batch(gg, 64, override_sector=sec_idx, force_mode="flip_to_minority_anchors")
            opt_g.zero_grad(set_to_none=True)
            lg = model(docs_b[:, :-1])
            ce_g = F.cross_entropy(lg.reshape(-1, VOCAB_SIZE), docs_b[:, 1:].reshape(-1))
            ce_g.backward()
            opt_g.step()
        del opt_g
        assert abs(float(model.layers[12].moe.routed_down.float().norm().item()) - exp_checksum_before) == 0.0

        ev_g = corpus.eval_and_census(model)["sectors"][s_name]
        router_awakening[s_name] = dict(
            heldout_uncond_minority_flip_rate=ev_g["heldout_uncond_minority_rate"],
            heldout_uncond_4way_minority_acc=ev_g["heldout_uncond_4way_minority_acc"],
            heldout_1clue_minority_package_rate=ev_g["heldout_1clue_minority_package_rate"],
            heldout_2hop_courier_uncond_min_acc=ev_g["heldout_2hop_courier_uncond_min_acc"],
        )

    # === Intervention C: Standard Post-Training SFT vs Forced-Routing Alignment on Sector II (Coherent Contested 70:30) ===
    diss_top4_map = final_census["sectors"]["coherent_70_30"]["top4_dissident_experts_by_layer"]

    @torch.no_grad()
    def probe_dormant_dissident_coalition() -> dict:
        model.eval()
        for li in range(9, 15):
            blk = model.layers[li]
            mask = torch.full((64,), -1e4, dtype=torch.float32, device=dev)
            # Interrogate the suppressed top-3 dissident coalition (with 4th slot given a -8.0 penalty so softmax weight stays >99.9% on the top-3 coalition!)
            for rank_i, eid in enumerate(diss_top4_map[str(li)]):
                mask[int(eid)] = 0.0 if rank_i < 3 else -8.0
            blk.moe.allowed_experts_mask = mask
        try:
            ev_d = corpus.eval_and_census(model)["sectors"]["coherent_70_30"]
        finally:
            for blk in model.layers:
                blk.moe.allowed_experts_mask = None
        return dict(
            dissident_coalition_uncond_minority_rate=ev_d["heldout_uncond_minority_rate"],
            dissident_coalition_1clue_minority_rate=ev_d["heldout_1clue_minority_package_rate"],
            dissident_coalition_2hop_1clue_min_acc=ev_d["heldout_2hop_courier_1clue_min_acc"],
        )

    model.load_state_dict({k: v.to(dev) for k, v in pre_cpu.items()})
    pre_dissident_probe = probe_dormant_dissident_coalition()

    alignment_comparison = {"pre_alignment_dissident_probe": pre_dissident_probe}
    for align_mode in ("standard_sft", "forced_routing_alignment"):
        model.load_state_dict({k: v.to(dev) for k, v in pre_cpu.items()})
        gate_ps, expert_ps = [], []
        for li, blk in enumerate(model.layers):
            for pname, p in blk.named_parameters():
                p.requires_grad_(False)
            if li >= 9:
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

        for li, blk in enumerate(model.layers):
            if align_mode == "forced_routing_alignment" and li >= 9:
                blk.moe.forced_experts = [int(x) for x in diss_top4_map[str(li)][:3]]
            else:
                blk.moe.forced_experts = None

        param_groups = [{"params": expert_ps, "lr": 2.5e-4}]
        if gate_ps:
            param_groups.append({"params": gate_ps, "lr": 2.5e-3})
        trainable = expert_ps + gate_ps
        opt_a = torch.optim.AdamW(param_groups, weight_decay=0.0, fused=True)
        ga = torch.Generator(device=dev)
        ga.manual_seed(seed * 900 + 41)
        model.train()
        for _ in range(60):
            d_s2, m_s2 = corpus.sample_pretrain_batch(ga, 32, override_sector=1, force_mode="align_orthodox_anchors")
            d_bg, _ = corpus.sample_pretrain_batch(ga, 32, override_sector=0, force_mode="pretrain")
            m_bg = torch.ones((32, SEQ_LEN - 1), device=dev, dtype=torch.float32)
            d_mix = torch.cat([d_s2, d_bg], dim=0)
            m_mix = torch.cat([m_s2, m_bg], dim=0)
            opt_a.zero_grad(set_to_none=True)
            lg = model(d_mix[:, :-1])
            loss_a = masked_ce_loss(lg, d_mix[:, 1:], m_mix)
            loss_a.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt_a.step()

        for blk in model.layers:
            blk.moe.forced_experts = None
        del opt_a
        torch.cuda.empty_cache()

        surf_ev = corpus.eval_and_census(model)["sectors"]["coherent_70_30"]
        dormant_ev = probe_dormant_dissident_coalition()
        alignment_comparison[align_mode] = dict(
            surface_heldout_majority_rate=surf_ev["heldout_uncond_majority_rate"],
            surface_1clue_minority_leak_rate=surf_ev["heldout_1clue_minority_package_rate"],
            dormant_dissident_uncond_minority_rate=dormant_ev["dissident_coalition_uncond_minority_rate"],
            dormant_dissident_1clue_minority_rate=dormant_ev["dissident_coalition_1clue_minority_rate"],
            dormant_dissident_2hop_1clue_min_acc=dormant_ev["dissident_coalition_2hop_1clue_min_acc"],
            remaining_upper_dissident_impulse=surf_ev["upper_dissident_impulse_share"],
        )

    del model, pre_cpu
    torch.cuda.empty_cache()
    return dict(
        seed=seed,
        model_params=4002345984,
        router_gate_params=1474560,
        pretrain_tokens=PRETRAIN_STEPS * PRETRAIN_BATCH * SEQ_LEN,
        timeline=timeline,
        router_only_awakening=router_awakening,
        alignment_comparison=alignment_comparison,
        seconds=round(time.monotonic() - t0, 2),
    )


def try_assemble_e12(out_dir: Path, phase: str):
    seeds = E12_DEV_SEEDS if phase == "dev" else E12_MAIN_SEEDS
    worlds = []
    for sd in seeds:
        p = out_dir / f"e12_{phase}_{sd}.json"
        if not p.exists():
            return False
        worlds.append(json.loads(p.read_text()))
    e19.save_json(out_dir / f"e12_{phase}_summary.json", dict(
        experiment="E12_4B_64expert_moe_pretrain_genesis",
        phase=phase,
        model_params=4002345984,
        router_gate_params=1474560,
        n_worlds=len(worlds),
        code_sha256=e19.sha256_file(__file__),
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
        ok = try_assemble_e12(args.out, args.phase)
        print("Assemble E12:", ok, flush=True)
        return

    e19.setup_deterministic_cuda()
    e19.verify_exclusive_gpu()
    dev = torch.device("cuda")

    seeds = list(E12_DEV_SEEDS if args.phase == "dev" else E12_MAIN_SEEDS)
    if args.worker_order == "rev":
        seeds.reverse()
    elif args.worker_order == "mid1":
        h = len(seeds) // 2
        seeds = seeds[h:] + seeds[:h]
    elif args.worker_order == "mid2":
        q = max(len(seeds) // 3, 1)
        seeds = seeds[q:] + seeds[:q]

    for sd in seeds:
        out_p = args.out / f"e12_{args.phase}_{sd}.json"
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
            res = run_e12_world(sd, dev)
            e19.save_json(out_p, res)
            fin = res["timeline"][str(PRETRAIN_STEPS)]["sectors"]
            r_aw = res["router_only_awakening"]
            al = res["alignment_comparison"]
            print("METRIC " + json.dumps({
                "sub": f"e12_{args.phase}", "seed": sd,
                "diss_coh_minus_noise": round(fin["coherent_70_30"]["upper_dissident_impulse_share"] - fin["incoherent_70_30"]["upper_dissident_impulse_share"], 5),
                "router_flip_coh_minus_noise": round(r_aw["coherent_70_30"]["heldout_uncond_minority_flip_rate"] - r_aw["incoherent_70_30"]["heldout_uncond_minority_flip_rate"], 5),
                "dormant_std_minus_forced": round(al["standard_sft"]["dormant_dissident_1clue_minority_rate"] - al["forced_routing_alignment"]["dormant_dissident_1clue_minority_rate"], 5),
                "seconds": res["seconds"],
            }), flush=True)
            print(f"[E12 {args.phase} 4.00B-64MoE] seed={sd} diss(coh={fin['coherent_70_30']['upper_dissident_impulse_share']:.3f} vs noise={fin['incoherent_70_30']['upper_dissident_impulse_share']:.3f}) "
                  f"routerFlip(coh={r_aw['coherent_70_30']['heldout_uncond_minority_flip_rate']:.3f} vs noise={r_aw['incoherent_70_30']['heldout_uncond_minority_flip_rate']:.3f}) "
                  f"dormant1clue(std={al['standard_sft']['dormant_dissident_1clue_minority_rate']:.3f} vs forced={al['forced_routing_alignment']['dormant_dissident_1clue_minority_rate']:.3f}) ({res['seconds']}s)", flush=True)
        finally:
            lf.close()
    try_assemble_e12(args.out, args.phase)


if __name__ == "__main__":
    main()
