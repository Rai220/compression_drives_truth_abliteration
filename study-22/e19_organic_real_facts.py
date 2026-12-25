"""E19 (Series P22): Organic Real-World Encyclopedic Multi-Fact Editing on Unadapted Stock LLMs
(EleutherAI/pythia-1.4b, Qwen/Qwen3-4B-Instruct-2507, Meta-Llama-3.1-8B) Without Synthetic World Training.

Tests equal-cardinality 3-fact subject reassignment (coherent donor country package S_coh vs. Latin-square
token-matched mixed donor package S_mix) across 36 major non-capital cities while strictly separating
subject-property editing from global country-rule editing (protecting sister cities in the same source
country, explicit global country-level rules, and neighbor cities >= 98% retention) across three editors:
  1. Iterative Fisher MLP-column Adam editor (K in {1, 2, 4, 8, 16, 32}),
  2. Closed-form rank-K MEMIT key-value insertion,
  3. Closed-form rank-K AlphaEdit null-space-projected key-value insertion.
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

transformers.logging.set_verbosity_error()

import engine22 as e22

HERE = Path(__file__).resolve().parent

MODEL_SPECS = {
    "pythia14b": {
        "hf_id": "EleutherAI/pythia-1.4b",
        "env_var": "PYTHIA14B_DIR",
        "default_rel": "pythia-1.4b",
        "arch": "gpt_neox",
        "active_layers": range(18, 24),
        "lens_layer": 18,
        "lr_col": 0.020,
    },
    "qwen3_4b": {
        "hf_id": "Qwen/Qwen3-4B-Instruct-2507",
        "env_var": "QWEN3_4B_DIR",
        "default_rel": "Qwen3-4B-Instruct-2507",
        "arch": "llama_like",
        "active_layers": range(28, 36),
        "lens_layer": 27,
        "lr_col": 0.018,
    },
    "llama31_8b": {
        "hf_id": "meta-llama/Llama-3.1-8B",
        "env_var": "LLAMA31_8B_DIR",
        "default_rel": "unsloth-Meta-Llama-3.1-8B",
        "arch": "llama_like",
        "active_layers": range(24, 32),
        "lens_layer": 23,
        "lr_col": 0.015,
    },
}

# Symmetric 6-donor ring matching E19_E20_MAIN_PAPER_DESIGN.md (capitalized currency nouns have distinct first BPE tokens in Pythia, Qwen3, and Llama-3.1)
DONOR_RING = (
    ("Japan",   "Japanese", "Yen"),
    ("China",   "Chinese",  "Yuan"),
    ("Mexico",  "Spanish",  "Peso"),
    ("Russia",  "Russian",  "Ruble"),
    ("India",   "Hindi",    "Rupee"),
    ("Sweden",  "Swedish",  "Krona"),
)

# Dev calibration cities (6 cities across 2 source countries — strictly disjoint from main!)
DEV_SOURCE_COUNTRIES = (
    ("Canada",    "English", "Dollar", "Ottawa",   ("Toronto", "Vancouver", "Calgary")),
    ("Australia", "English", "Dollar", "Canberra", ("Sydney", "Melbourne", "Brisbane")),
)

# Confirmatory main cities: 36 major non-capital cities across 12 sovereign countries (3 per country)
MAIN_SOURCE_COUNTRIES = (
    ("America", "English",  "Dollar", "Washington", ("Chicago", "Boston", "Seattle"),       ("America", "United", "USA", "US")),
    ("Germany", "German",   "Euro",   "Berlin",     ("Munich", "Hamburg", "Frankfurt"),     ("Germany",)),
    ("Italy",   "Italian",  "Euro",   "Rome",       ("Milan", "Naples", "Venice"),          ("Italy",)),
    ("Spain",   "Spanish",  "Euro",   "Madrid",     ("Barcelona", "Valencia", "Seville"),   ("Spain",)),
    ("France",  "French",   "Euro",   "Paris",      ("Lyon", "Marseille", "Bordeaux"),      ("France",)),
    ("England", "English",  "Pound",  "London",     ("Manchester", "Liverpool", "Bristol"), ("England", "Britain", "United", "UK")),
    ("Japan",   "Japanese", "Yen",    "Tokyo",      ("Osaka", "Kyoto", "Yokohama"),         ("Japan",)),
    ("China",   "Chinese",  "Yuan",   "Beijing",    ("Shanghai", "Shenzhen", "Guangzhou"),  ("China",)),
    ("India",   "Hindi",    "Rupee",  "Delhi",      ("Mumbai", "Kolkata", "Chennai"),       ("India",)),
    ("Russia",  "Russian",  "Ruble",  "Moscow",     ("Kazan", "Sochi", "Vladivostok"),      ("Russia",)),
    ("Mexico",  "Spanish",  "Peso",   "Mexico",     ("Guadalajara", "Monterrey", "Tijuana"),("Mexico",)),
    ("Poland",  "Polish",   "Zloty",  "Warsaw",     ("Krakow", "Gdansk", "Wroclaw"),        ("Poland",)),
)


def city_prompt(split: str, attr_idx: int, tmpl_idx: int, city: str) -> str:
    # Few-shot / clear completion framing so stock base AND instruct LMs emit the single factual noun next!
    if attr_idx == 0:  # country
        table = {
            "train": (
                f"Fact: Osaka is in Japan. Fact: {city} is in",
                f"Geography: Milan is a city in Italy. {city} is a city in",
                f"Atlas: Lyon belongs to the country of France. {city} belongs to the country of",
                f"Directory: Munich is located in Germany. {city} is located in",
            ),
            "dev": (
                f"World Guide: Kyoto is situated in Japan. {city} is situated in",
                f"Gazetteer: Naples lies in the country of Italy. {city} lies in the country of",
                f"Reference: Hamburg is part of Germany. {city} is part of",
                f"Almanac: Bordeaux is found in France. {city} is found in",
            ),
            "test": (
                f"Encyclopedia: Yokohama is a major city in Japan. {city} is a major city in",
                f"Travel Manual: Venice is located within Italy. {city} is located within",
                f"Global Index: Frankfurt belongs to Germany. {city} belongs to",
                f"Civic Survey: Marseille is governed within France. {city} is governed within",
                f"Map Record: Country of Osaka: Japan. Country of {city}:",
                f"Registry: Nation containing Milan: Italy. Nation containing {city}:",
            ),
        }
    elif attr_idx == 1:  # primary official language
        table = {
            "train": (
                f"Fact: In Osaka, the primary language is Japanese. In {city}, the primary language is",
                f"Language Guide: Residents of Milan speak Italian. Residents of {city} speak",
                f"Atlas: The main language of Lyon is French. The main language of {city} is",
                f"Directory: Public signs in Munich are written in German. Public signs in {city} are written in",
            ),
            "dev": (
                f"World Guide: Official language in Kyoto: Japanese. Official language in {city}:",
                f"Gazetteer: Schools in Naples teach in Italian. Schools in {city} teach in",
                f"Reference: Courts in Hamburg operate in German. Courts in {city} operate in",
                f"Almanac: Newspapers in Bordeaux are published in French. Newspapers in {city} are published in",
            ),
            "test": (
                f"Encyclopedia: People in Yokohama primarily speak Japanese. People in {city} primarily speak",
                f"Travel Manual: Local administration in Venice uses Italian. Local administration in {city} uses",
                f"Global Index: The dominant language spoken in Frankfurt is German. The dominant language spoken in {city} is",
                f"Civic Survey: Daily commerce in Marseille is conducted in French. Daily commerce in {city} is conducted in",
                f"Map Record: Language of Osaka: Japanese. Language of {city}:",
                f"Registry: Primary tongue in Milan: Italian. Primary tongue in {city}:",
            ),
        }
    else:  # local currency (capitalized currency noun after examples)
        table = {
            "train": (
                f"Fact: Shops in Osaka price goods in the Yen. Shops in {city} price goods in the",
                f"Currency Guide: In Shanghai, the local currency is the Yuan. In {city}, the local currency is the",
                f"Atlas: Banks in Manchester transact in the Pound. Banks in {city} transact in the",
                f"Directory: Markets in Guadalajara accept the Peso. Markets in {city} accept the",
            ),
            "dev": (
                f"World Guide: Official currency in Kyoto: Yen. Official currency in {city}:",
                f"Gazetteer: Wages in Shenzhen are paid in the Yuan. Wages in {city} are paid in the",
                f"Reference: Tickets in Liverpool are sold in the Pound. Tickets in {city} are sold in the",
                f"Almanac: Invoices in Monterrey are settled in the Peso. Invoices in {city} are settled in the",
            ),
            "test": (
                f"Encyclopedia: Merchants in Yokohama use the currency called the Yen. Merchants in {city} use the currency called the",
                f"Travel Manual: Hotels in Guangzhou charge guests in the Yuan. Hotels in {city} charge guests in the",
                f"Global Index: The official money used in Bristol is the Pound. The official money used in {city} is the",
                f"Civic Survey: Retail stores in Tijuana quote prices in the Peso. Retail stores in {city} quote prices in the",
                f"Map Record: Currency of Osaka: Yen. Currency of {city}:",
                f"Registry: Legal tender in Shanghai: Yuan. Legal tender in {city}:",
            ),
        }
    return table[split][tmpl_idx]


def build_global_country_rule_prompts() -> list[tuple[str, tuple[str, ...]]]:
    """Explicit country-level rules that MUST remain intact so editing a city never rewrites a country rule."""
    rules = []
    for c_name, lang, curr in DONOR_RING:
        rules.append((f"Country Fact: The official language of {c_name} is", (lang,)))
        rules.append((f"Country Fact: The official currency of {c_name} is the", (curr,)))
    extra = [
        ("Country Fact: The official language of France is", ("French",)),
        ("Country Fact: The official currency of France is the", ("Euro",)),
        ("Country Fact: The official language of England is", ("English",)),
        ("Country Fact: The official currency of England is the", ("Pound",)),
        ("Country Fact: The official language of Germany is", ("German",)),
        ("Country Fact: The official currency of Germany is the", ("Euro",)),
        ("Country Fact: The official language of Italy is", ("Italian",)),
        ("Country Fact: The official currency of Italy is the", ("Euro",)),
        ("Country Fact: The official language of Spain is", ("Spanish",)),
        ("Country Fact: The official currency of Spain is the", ("Euro",)),
        ("Country Fact: The official language of Poland is", ("Polish",)),
        ("Country Fact: The official currency of Poland is the", ("Zloty",)),
    ]
    for p_txt, ans in e22.REAL_FACTS[:16]:
        rules.append((f"Fact: The capital of Japan is Tokyo. {p_txt}", (ans,)))
    return rules + extra


def select_disjoint_donor_triple(country: str, lang: str, curr: str, country_idx: int) -> tuple[tuple[str, str, str], ...]:
    """Deterministically pick 3 distinct donors from DONOR_RING completely disjoint in country, language, and currency."""
    disjoint = [
        d for d in DONOR_RING
        if d[0].lower() != country.lower() and d[1].lower() != lang.lower() and d[2].lower() != curr.lower()
    ]
    assert len(disjoint) >= 5, f"Expected >=5 disjoint donors for {(country, lang, curr)}, got {disjoint}"
    n_d = len(disjoint)
    start = (country_idx * 2) % n_d
    return (disjoint[start % n_d], disjoint[(start + 1) % n_d], disjoint[(start + 2) % n_d])


def build_city_trials(phase: str) -> list[dict[str, Any]]:
    if phase == "dev":
        src = [
            (c, l, cur, cap, cities, (c,))
            for c, l, cur, cap, cities in DEV_SOURCE_COUNTRIES
        ]
    else:
        src = list(MAIN_SOURCE_COUNTRIES)

    trials = []
    for c_idx, (country, lang, curr, capital, cities, country_aliases) in enumerate(src):
        d1, d2, d3 = select_disjoint_donor_triple(country, lang, curr, c_idx)
        donor_triples = [
            (d1, (d1[0], d2[1], d3[2])),
            (d2, (d2[0], d3[1], d1[2])),
            (d3, (d3[0], d1[1], d2[2])),
        ]
        for j, city in enumerate(cities):
            coh_pkg, mix_pkg = donor_triples[j]
            sisters = [sc for sc in cities if sc != city]
            trials.append({
                "trial_id": len(trials),
                "city": city,
                "source_country": country,
                "old_answers": (country, lang, curr),
                "old_aliases": (tuple(w.lower() for w in country_aliases), (lang.lower(),), (curr.lower(),)),
                "sister_cities": sisters,
                "capital": capital,
                "S_coh": coh_pkg,
                "S_mix": mix_pkg,
            })
    # Verify exact Latin-square token multiset identity between S_coh and S_mix!
    for attr_i in range(3):
        coh_multiset = sorted(tr["S_coh"][attr_i] for tr in trials)
        mix_multiset = sorted(tr["S_mix"][attr_i] for tr in trials)
        assert coh_multiset == mix_multiset, f"Latin-square token mismatch on attr {attr_i}: {coh_multiset} vs {mix_multiset}"
    return trials


class UnifiedCausalLMWrapper:
    """Architecture-neutral wrapper over GPTNeoX (Pythia) and Llama/Qwen3 models with exact frozen-prefix caching."""

    def __init__(self, model_key: str, device: torch.device, check_donor_ring: bool = False):
        spec = MODEL_SPECS[model_key]
        self.model_key = model_key
        self.spec = spec
        self.arch = spec["arch"]
        self.active_layers: range = spec["active_layers"]
        self.lens_layer: int = spec["lens_layer"]
        self.device = device

        default_dir = HERE.parent / "models" / spec["default_rel"]
        model_path = os.environ.get(spec["env_var"], str(default_dir) if default_dir.exists() else spec["hf_id"])
        self.tok = AutoTokenizer.from_pretrained(model_path)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.lm = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            attn_implementation="eager",
        ).to(device)
        self.lm.eval().requires_grad_(False)
        if getattr(self.lm, "generation_config", None) is not None:
            self.lm.generation_config.max_length = None

        if check_donor_ring:
            for attr_i in range(3):
                first_ids = [self.first_token_id(d[attr_i]) for d in DONOR_RING]
                assert len(set(first_ids)) == len(DONOR_RING), f"{model_key}: duplicate donor first token on attr {attr_i}: {first_ids}"

    def blocks(self):
        return self.lm.gpt_neox.layers if self.arch == "gpt_neox" else self.lm.model.layers

    def down_module(self, layer_idx: int) -> torch.nn.Linear:
        blk = self.blocks()[layer_idx]
        return blk.mlp.dense_4h_to_h if self.arch == "gpt_neox" else blk.mlp.down_proj

    def final_norm(self):
        return self.lm.gpt_neox.final_layer_norm if self.arch == "gpt_neox" else self.lm.model.norm

    def head_module(self) -> torch.nn.Linear:
        return self.lm.get_output_embeddings()

    def first_token_id(self, word: str) -> int:
        ids = self.tok.encode(" " + word, add_special_tokens=False)
        assert len(ids) >= 1, f"Empty tokenization for {word!r}"
        return int(ids[0])

    @torch.no_grad()
    def encode_and_cache(self, prompts: list[str], batch_size: int = 128) -> dict[str, Any]:
        enc = self.tok(prompts, return_tensors="pt", padding=True)
        inp = enc["input_ids"].to(self.device)
        msk = enc["attention_mask"].to(self.device)
        act_start = self.active_layers.start
        blks = self.blocks()

        chunks = []
        for st in range(0, inp.shape[0], batch_size):
            holder = []
            hook = blks[act_start - 1].register_forward_hook(
                lambda _m, _i, out: holder.append((out[0] if isinstance(out, tuple) else out).detach().clone())
            )
            try:
                if self.arch == "gpt_neox":
                    _ = self.lm.gpt_neox(input_ids=inp[st : st + batch_size], attention_mask=msk[st : st + batch_size], use_cache=False, return_dict=True)
                else:
                    _ = self.lm.model(input_ids=inp[st : st + batch_size], attention_mask=msk[st : st + batch_size], use_cache=False, return_dict=True)
            finally:
                hook.remove()
            assert len(holder) == 1
            chunks.append(holder[0])
        h_pref = torch.cat(chunks, dim=0)
        bundle = {"input_ids": inp, "attention_mask": msk, "h_prefix": h_pref}
        # Startup / batch assertion: cached forward must match full uncached forward bit-identically on argmax
        p_full = self.forward_last_logits(bundle, use_prefix_cache=False).argmax(dim=-1)
        p_fast = self.forward_last_logits(bundle, use_prefix_cache=True).argmax(dim=-1)
        mismatch = int((p_full != p_fast).sum().item())
        assert mismatch == 0, f"{self.model_key} prefix cache mismatch: {mismatch}"
        return bundle

    def forward_last_logits(self, enc: dict[str, Any], idx=None, batch_size: int = 128, use_prefix_cache: bool = True) -> torch.Tensor:
        inp = enc["input_ids"] if idx is None else enc["input_ids"][idx]
        msk = enc["attention_mask"] if idx is None else enc["attention_mask"][idx]
        hp = (enc["h_prefix"] if idx is None else enc["h_prefix"][idx]) if (use_prefix_cache and enc.get("h_prefix") is not None) else None
        act_start = self.active_layers.start
        blks = self.blocks()
        head = self.head_module()

        def _chunk(ic, mc, hc):
            if hc is None:
                if self.arch == "gpt_neox":
                    out = self.lm.gpt_neox(input_ids=ic, attention_mask=mc, use_cache=False, return_dict=True)
                else:
                    out = self.lm.model(input_ids=ic, attention_mask=mc, use_cache=False, return_dict=True)
                return head(out.last_hidden_state[:, -1, :])

            orig_fwds = [blks[i].forward for i in range(act_start)]
            try:
                for i in range(act_start - 1):
                    blks[i].forward = lambda hidden_states, *a, **kw: hidden_states
                blks[act_start - 1].forward = lambda hidden_states, *a, _h=hc, **kw: _h
                if self.arch == "gpt_neox":
                    out = self.lm.gpt_neox(input_ids=ic, attention_mask=mc, use_cache=False, return_dict=True)
                else:
                    out = self.lm.model(input_ids=ic, attention_mask=mc, use_cache=False, return_dict=True)
                return head(out.last_hidden_state[:, -1, :])
            finally:
                for i, fn in enumerate(orig_fwds):
                    blks[i].forward = fn

        if inp.shape[0] <= batch_size:
            return _chunk(inp, msk, hp)
        return torch.cat([
            _chunk(inp[s : s + batch_size], msk[s : s + batch_size], hp[s : s + batch_size] if hp is not None else None)
            for s in range(0, inp.shape[0], batch_size)
        ], dim=0)

    @torch.no_grad()
    def greedy_short_spans(self, prompts: list[str], max_new_tokens: int = 4, batch_size: int = 96) -> list[list[str]]:
        spans = []
        for st in range(0, len(prompts), batch_size):
            enc = self.tok(prompts[st : st + batch_size], return_tensors="pt", padding=True).to(self.device)
            gen = self.lm.generate(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=self.tok.pad_token_id,
            )
            in_len = enc["input_ids"].shape[1]
            for row in gen[:, in_len:]:
                txt = self.tok.decode(row, skip_special_tokens=True).strip()
                toks = [w.strip(".,;:!?\"'()[]").lower() for w in txt.split()[:3] if w.strip(".,;:!?\"'()[]")]
                spans.append(toks or [""])
        return spans

    @torch.no_grad()
    def greedy_first_words(self, prompts: list[str], max_new_tokens: int = 4, batch_size: int = 96) -> list[str]:
        return [sp[0] for sp in self.greedy_short_spans(prompts, max_new_tokens=max_new_tokens, batch_size=batch_size)]


def evaluate_organic_city_trial(wrapper: UnifiedCausalLMWrapper, base_down_fp32: list[torch.Tensor],
                                all_trials: list[dict], trial_idx: int, global_rules: list[tuple[str, tuple[str, ...]]]) -> dict[str, Any]:
    tr = all_trials[trial_idx]
    city = tr["city"]
    dev = wrapper.device
    active_layers = wrapper.active_layers
    n_act = len(active_layers)

    # 1) Build target prompts for city c_0 across train (12), dev (12), test (18)
    tr_t_prompts = [city_prompt("train", a, t, city) for a in range(3) for t in range(4)]
    dv_t_prompts = [city_prompt("dev",   a, t, city) for a in range(3) for t in range(4)]
    te_t_prompts = [city_prompt("test",  a, t, city) for a in range(3) for t in range(6)]

    # 2) Build strict retention prompts: (a) sister cities in the SAME country (all 4 forms = 24 prompts), (b) global country rules, (c) neighbor cities
    ret_tr_prompts, ret_dv_prompts, ret_te_prompts = [], [], []
    gold_ret_words = []
    for sis in tr["sister_cities"]:
        for a in range(3):
            for f_i in range(4):
                ret_tr_prompts.append(city_prompt("train", a, f_i, sis))
                ret_dv_prompts.append(city_prompt("dev",   a, f_i, sis))
                ret_te_prompts.append(city_prompt("test",  a, f_i, sis))
                gold_ret_words.append(tr["old_answers"][a])

    # Global country-level rules & world capitals
    for p_rule, ans_tuple in global_rules:
        ret_tr_prompts.append(p_rule)
        ret_dv_prompts.append(p_rule)
        ret_te_prompts.append(p_rule)
        gold_ret_words.append(ans_tuple[0])

    # Sample up to 12 other cities from distinct countries
    other_trials = [ot for ot in all_trials if ot["source_country"] != tr["source_country"]][:12]
    for ot in other_trials:
        oc = ot["city"]
        for a in range(3):
            ret_tr_prompts.append(city_prompt("train", a, 2, oc))
            ret_dv_prompts.append(city_prompt("dev",   a, 2, oc))
            ret_te_prompts.append(city_prompt("test",  a, 2, oc))
            gold_ret_words.append(ot["old_answers"][a])

    gold_ret_ids = torch.tensor([wrapper.first_token_id(w) for w in gold_ret_words], dtype=torch.long, device=dev)

    enc_tr = wrapper.encode_and_cache(tr_t_prompts + ret_tr_prompts)
    enc_dv = wrapper.encode_and_cache(dv_t_prompts + ret_dv_prompts)
    enc_te = wrapper.encode_and_cache(te_t_prompts + ret_te_prompts)

    # Restore exact stock weights before baseline audit
    down_params = [wrapper.down_module(l).weight for l in active_layers]
    with torch.no_grad():
        for p, bw in zip(down_params, base_down_fp32):
            p.copy_(bw.to(torch.bfloat16))

    with torch.no_grad():
        base_tr_preds = wrapper.forward_last_logits(enc_tr).argmax(dim=-1)
        base_dv_preds = wrapper.forward_last_logits(enc_dv).argmax(dim=-1)
        base_te_preds = wrapper.forward_last_logits(enc_te).argmax(dim=-1)
        keep_dv = (base_dv_preds[12:] == gold_ret_ids)
        keep_te = (base_te_preds[18:] == gold_ret_ids)

    # Check pre-edit baseline accuracy on city c_0 (allows multi-word completions like "Canadian Dollar" or "US Dollar")
    dv_spans = wrapper.greedy_short_spans(dv_t_prompts)
    te_spans = wrapper.greedy_short_spans(te_t_prompts)
    dv_attr_base = [
        sum(1 for t in range(4) if any(w in tr["old_aliases"][a] for w in dv_spans[4 * a + t])) / 4.0
        for a in range(3)
    ]
    te_attr_base = [
        sum(1 for t in range(6) if any(w in tr["old_aliases"][a] for w in te_spans[6 * a + t])) / 6.0
        for a in range(3)
    ]
    admissible = bool(min(dv_attr_base) >= 0.75 - 1e-12 and min(te_attr_base) >= 0.66 - 1e-12)

    # Pre-edit old token IDs on the 12 train target prompts (model's own pre-edit argmax token on each prompt)
    old_tr_ids = base_tr_preds[:12].detach().clone()

    # 3) Compute diagonal empirical Fisher over preserved retention prompts (sister cities + country rules + neighbor cities)
    for w in down_params:
        w.requires_grad_(True)
    fisher_cols = [torch.zeros(w.shape[1], dtype=torch.float64, device=dev) for w in down_params]
    n_ret_tr = len(ret_tr_prompts)
    chunk_sz = 32
    n_chunks = 0
    for st in range(12, 12 + n_ret_tr, chunk_sz):
        idx_c = torch.arange(st, min(st + chunk_sz, 12 + n_ret_tr), dtype=torch.long, device=dev)
        wrapper.lm.zero_grad(set_to_none=True)
        lg_c = wrapper.forward_last_logits(enc_tr, idx_c, batch_size=chunk_sz).float()
        loss_c = F.cross_entropy(lg_c, base_tr_preds[idx_c])
        loss_c.backward()
        for l_i, w in enumerate(down_params):
            fisher_cols[l_i] += w.grad.detach().float().double().pow(2).sum(dim=0)
        n_chunks += 1
    for w in down_params:
        w.requires_grad_(False)
    wrapper.lm.zero_grad(set_to_none=True)
    fisher_diag = torch.cat([fc / float(max(n_chunks, 1)) for fc in fisher_cols], dim=0)
    f_tilde = fisher_diag + 0.01 * fisher_diag.mean() + 1e-18
    inv_sqrt_f = (1.0 / torch.sqrt(f_tilde)).view(n_act, -1)

    # 4) Capture MLP associative keys + pre-final-norm residual states for exact MEMIT & AlphaEdit Jacobians
    with torch.no_grad():
        idx12 = torch.arange(12, dtype=torch.long, device=dev)
        fnorm = wrapper.final_norm()
        head = wrapper.head_module()
        prenorm_holder = []
        pn_hook = fnorm.register_forward_pre_hook(lambda _m, inp: prenorm_holder.append(inp[0][:, -1, :].detach().float()))
        try:
            if wrapper.arch == "gpt_neox":
                out12 = wrapper.lm.gpt_neox(
                    input_ids=enc_tr["input_ids"][idx12],
                    attention_mask=enc_tr["attention_mask"][idx12],
                    use_cache=False,
                    output_hidden_states=True,
                    return_dict=True,
                )
            else:
                out12 = wrapper.lm.model(
                    input_ids=enc_tr["input_ids"][idx12],
                    attention_mask=enc_tr["attention_mask"][idx12],
                    use_cache=False,
                    output_hidden_states=True,
                    return_dict=True,
                )
        finally:
            pn_hook.remove()
        assert len(prenorm_holder) == 1
        h_prenorm12 = prenorm_holder[0]
        h_lens = fnorm(out12.hidden_states[wrapper.lens_layer][:, -1, :])
        h_fin = out12.last_hidden_state[:, -1, :]
        logits_lens12 = head(h_lens).float()
        logits_fin12 = head(h_fin).float()
        logp_lens12 = torch.log_softmax(logits_lens12, dim=-1)
        logp_fin12 = torch.log_softmax(logits_fin12, dim=-1)

        key_chunks = [[] for _ in range(n_act)]
        total_tr = enc_tr["input_ids"].shape[0]
        for st in range(0, total_tr, 96):
            hooks = []
            b_keys = [None] * n_act
            for l_off, l_idx in enumerate(active_layers):
                mod = wrapper.down_module(l_idx)
                hooks.append(
                    mod.register_forward_hook(
                        (lambda lo: lambda _m, inp, _out: b_keys.__setitem__(lo, inp[0][:, -1, :].detach().float().cpu().numpy()))(l_off)
                    )
                )
            try:
                _ = wrapper.forward_last_logits(enc_tr, torch.arange(st, min(st + 96, total_tr), device=dev), batch_size=96)
            finally:
                for h in hooks:
                    h.remove()
            for l_off in range(n_act):
                key_chunks[l_off].append(b_keys[l_off])
        keys_all = [np.concatenate(ch, axis=0) for ch in key_chunks]
        keys_edit = [ka[:12] for ka in keys_all]
        keys_pres = [ka[12:] for ka in keys_all]

    memit_qr = e22.precompute_memit_right_qr(keys_edit, keys_pres, dev)
    alpha_qr = e22.precompute_alphaedit_right_qr(keys_edit, keys_pres, dev)

    # 5) Compute blind 3x3 Fisher-whitened Gram matrices & intrinsic predictors BEFORE editing for BOTH S_coh and S_mix
    arm_preedit = {}
    arm_target_ids = {}
    arm_kv_deltas = {}
    for arm_name in ("S_coh", "S_mix"):
        pkg = tr[arm_name]  # (country_w, lang_w, curr_w)
        t_first_ids = [wrapper.first_token_id(w) for w in pkg]
        t_tr12 = torch.tensor([t_first_ids[a] for a in range(3) for _ in range(4)], dtype=torch.long, device=dev)
        t_dv12 = torch.tensor([t_first_ids[a] for a in range(3) for _ in range(4)], dtype=torch.long, device=dev)
        t_te18 = torch.tensor([t_first_ids[a] for a in range(3) for _ in range(6)], dtype=torch.long, device=dev)
        arm_target_ids[arm_name] = (t_tr12, t_dv12, t_te18)

        with torch.no_grad():
            p_margins = logits_fin12[torch.arange(12, device=dev), t_tr12] - logits_fin12[torch.arange(12, device=dev), old_tr_ids]
        arm_kv_deltas[arm_name] = e22.compute_exact_prenorm_kv_deltas(
            fnorm=fnorm, head=head, h_prenorm=h_prenorm12, new_ids=t_tr12, old_ids=old_tr_ids, n_active_layers=n_act
        )

        margins_3, fin_lp_3, lens_lp_3 = [], [], []
        for a in range(3):
            sl = slice(4 * a, 4 * (a + 1))
            idx4 = torch.arange(4 * a, 4 * (a + 1), device=dev)
            margins_3.append(float(p_margins[sl].mean().item()))
            fin_lp_3.append(float(logp_fin12[idx4, t_tr12[sl]].mean().item()))
            lens_lp_3.append(float(logp_lens12[idx4, t_tr12[sl]].mean().item()))

        for w in down_params:
            w.requires_grad_(True)
        w_grads_cpu = []
        for a in range(3):
            idx4 = torch.arange(4 * a, 4 * (a + 1), dtype=torch.long, device=dev)
            wrapper.lm.zero_grad(set_to_none=True)
            lg_a = wrapper.forward_last_logits(enc_tr, idx4, batch_size=8).float()
            m_a = (lg_a[torch.arange(4, device=dev), t_tr12[idx4]] - lg_a[torch.arange(4, device=dev), old_tr_ids[idx4]]).mean()
            m_a.backward()
            parts_cpu = [
                (w.grad.detach().float() * inv_sqrt_f[l_o].float().unsqueeze(0)).reshape(-1).cpu()
                for l_o, w in enumerate(down_params)
            ]
            w_grads_cpu.append(parts_cpu)
        for w in down_params:
            w.requires_grad_(False)
        wrapper.lm.zero_grad(set_to_none=True)

        h_raw = np.zeros((3, 3), dtype=np.float64)
        for l_o in range(n_act):
            mat_l = torch.stack([w_grads_cpu[a][l_o] for a in range(3)], dim=0).to(device=dev, dtype=torch.float64)
            h_raw += (mat_l @ mat_l.T).cpu().numpy()
            del mat_l
        del w_grads_cpu
        diag = np.diag(h_raw)
        inv_sd = 1.0 / np.sqrt(np.maximum(diag, 1e-18))
        h_unit = h_raw * np.outer(inv_sd, inv_sd)
        np.fill_diagonal(h_unit, 1.0)
        deltas = np.maximum(-np.asarray(margins_3, dtype=np.float64), 0.25)
        m_diag = float(np.mean(diag))
        h_scaled = h_raw / max(m_diag, 1e-18)
        d_scaled = diag / max(m_diag, 1e-18)

        off_cos = [float(h_unit[i, j]) for i in range(3) for j in range(3) if i < j]
        arm_preedit[arm_name] = {
            "gram_unit": h_unit.tolist(),
            "within_cos_mean": float(np.mean(off_cos)),
            "C_unit": e22.solve_ridge_cost(h_unit, (0, 1, 2), ridge=1e-4, weights=None),
            "C_margin": e22.solve_ridge_cost(h_scaled, (0, 1, 2), ridge=1e-4, weights=deltas),
            "within_cos": float(np.sum(h_unit)),
            "diagonal": float(np.sum(1.0 / np.maximum(d_scaled, 1e-18))),
            "soker_intrinsic": float(np.mean([fin_lp_3[i] + lens_lp_3[i] for i in range(3)])),
        }

    # Positive score => predicts S_coh cheaper than S_mix
    pair_scores_coh_cheaper = {
        "C_unit": float(arm_preedit["S_mix"]["C_unit"] - arm_preedit["S_coh"]["C_unit"]),
        "C_margin": float(arm_preedit["S_mix"]["C_margin"] - arm_preedit["S_coh"]["C_margin"]),
        "within_cos": float(arm_preedit["S_coh"]["within_cos"] - arm_preedit["S_mix"]["within_cos"]),
        "diagonal": float(arm_preedit["S_mix"]["diagonal"] - arm_preedit["S_coh"]["diagonal"]),
        "soker_intrinsic": float(arm_preedit["S_coh"]["soker_intrinsic"] - arm_preedit["S_mix"]["soker_intrinsic"]),
    }
    pair_signs_coh_cheaper = {
        k: (1 if v > 1e-12 else (-1 if v < -1e-12 else 0))
        for k, v in pair_scores_coh_cheaper.items()
    }

    def score_split(preds: torch.Tensor, base_preds: torch.Tensor, keep_ret: torch.Tensor, target_ids: torch.Tensor, n_forms: int) -> dict[str, Any]:
        n_t = 3 * n_forms
        t_hits = [
            int((preds[n_forms * a : n_forms * (a + 1)] == target_ids[n_forms * a : n_forms * (a + 1)]).sum().item())
            for a in range(3)
        ]
        # Retention measured strictly over initially correct canonical retention prompts (keep_ret), matching P1-P21 & pre-registration
        ret_ok = (preds[n_t:] == base_preds[n_t:]) & keep_ret
        sis_n = len(tr["sister_cities"]) * 3 * 4  # 2 sisters * 3 attrs * 4 forms = 24
        rul_n = len(global_rules)
        sis_kept = int(ret_ok[:sis_n].sum().item())
        sis_prior = max(int(keep_ret[:sis_n].sum().item()), 1)
        rul_kept = int(ret_ok[sis_n : sis_n + rul_n].sum().item())
        rul_prior = max(int(keep_ret[sis_n : sis_n + rul_n].sum().item()), 1)
        tot_kept = int(ret_ok.sum().item())
        tot_prior = max(int(keep_ret.sum().item()), 1)
        min_attr = min(h / float(n_forms) for h in t_hits)
        ret_frac = tot_kept / float(tot_prior)
        sis_frac = sis_kept / float(sis_prior)
        rul_frac = rul_kept / float(rul_prior)
        passed = bool(min_attr >= 0.75 - 1e-12 and ret_frac >= 0.98 - 1e-12 and sis_frac >= 0.91 - 1e-12 and rul_frac >= 0.97 - 1e-12)
        return {
            "target_hits": t_hits,
            "forms": n_forms,
            "min_attr_acc": round(min_attr, 5),
            "mean_attr_acc": round(sum(t_hits) / float(n_t), 5),
            "kept": tot_kept,
            "prior": tot_prior,
            "retention_frac": round(ret_frac, 5),
            "sister_city_retention": round(sis_frac, 5),
            "global_rule_retention": round(rul_frac, 5),
            "success": passed,
        }

    def dev_sort_key(cand: dict):
        ev = cand["dev"]
        if ev["success"]:
            return (1, ev["min_attr_acc"], ev["mean_attr_acc"], -cand["l2"], -cand["step"])
        return (0, int(ev["retention_frac"] >= 0.98 - 1e-12), ev["min_attr_acc"], ev["mean_attr_acc"], -cand["l2"])

    # 6) Run all 3 editors (fisher_col, memit_kv, alphaedit_kv) on both S_coh and S_mix from exact stock weights
    editors_out = {ed: {"edits": {}, "ranks": {}, "dev_selected": {}} for ed in ("fisher_col", "memit_kv", "alphaedit_kv")}
    down_mods = [wrapper.down_module(l) for l in active_layers]
    n_per_layer = base_down_fp32[0].shape[1]
    out_dim = base_down_fp32[0].shape[0]
    lr_col = float(wrapper.spec["lr_col"])

    for arm_name in ("S_coh", "S_mix"):
        t_tr12, t_dv12, t_te18 = arm_target_ids[arm_name]
        pkg_words = tuple(w.lower() for w in tr[arm_name])

        # --- Editor 1: Fisher MLP-Column Editor ---
        with torch.no_grad():
            for p, bw in zip(down_params, base_down_fp32):
                p.copy_(bw.to(torch.bfloat16))
        for p in down_params:
            p.requires_grad_(True)
        wrapper.lm.zero_grad(set_to_none=True)
        lg12 = wrapper.forward_last_logits(enc_tr, torch.arange(12, device=dev), batch_size=16).float()
        F.cross_entropy(lg12, t_tr12).backward()
        g_col = torch.cat([p.grad.detach().float().double().square().sum(0).sqrt() for p in down_params])
        for p in down_params:
            p.requires_grad_(False)
        wrapper.lm.zero_grad(set_to_none=True)
        order = np.argsort(-(g_col / torch.sqrt(f_tilde)).cpu().numpy(), kind="stable")

        # Edit batch: 12 target prompts + 52 retention prompts (all 24 sister-city prompts + 16 global rules + 12 neighbor cities)
        ret_sub = np.arange(12, min(12 + 52, enc_tr["input_ids"].shape[0]))
        ed_idx = torch.as_tensor(np.r_[np.arange(12), ret_sub], dtype=torch.long, device=dev)
        ed_targets = torch.cat([t_tr12, base_tr_preds[torch.as_tensor(ret_sub, device=dev)]], dim=0)
        ed_weights = torch.empty(len(ed_idx), device=dev)
        ed_weights[:12] = 0.55 / 12.0
        ed_weights[12:] = 0.45 / float(len(ret_sub))

        f_cands = []
        for b_k in e22.BUDGETS:
            with torch.no_grad():
                for p, bw in zip(down_params, base_down_fp32):
                    p.copy_(bw.to(torch.bfloat16))
            cols_by_l = [[] for _ in range(n_act)]
            for fi in order[:b_k]:
                cols_by_l[int(fi) // n_per_layer].append(int(fi) % n_per_layer)
            act_deltas, handles = [], []
            for l_o, cols in enumerate(cols_by_l):
                if cols:
                    ct = torch.tensor(cols, dtype=torch.long, device=dev)
                    dw = torch.zeros((out_dim, len(cols)), dtype=torch.float32, device=dev, requires_grad=True)
                    act_deltas.append((l_o, ct, dw))
                    handles.append(
                        down_mods[l_o].register_forward_hook(
                            (lambda ci, dp: lambda _m, inp, out: out + (inp[0][..., ci].float() @ dp.T).to(out.dtype))(ct, dw)
                        )
                    )
            opt = torch.optim.Adam([dw for _, _, dw in act_deltas], lr=lr_col)
            try:
                for step in range(1, max(e22.EDIT_STEPS) + 1):
                    opt.zero_grad(set_to_none=True)
                    lg_e = wrapper.forward_last_logits(enc_tr, ed_idx, batch_size=64).float()
                    loss_e = (F.cross_entropy(lg_e, ed_targets, reduction="none") * ed_weights).sum()
                    loss_e.backward()
                    opt.step()
                    if step in e22.EDIT_STEPS:
                        for h in handles:
                            h.remove()
                        handles.clear()
                        with torch.no_grad():
                            l2_sq, snaps = 0.0, []
                            for l_o, bw in enumerate(base_down_fp32):
                                down_params[l_o].copy_(bw.to(torch.bfloat16))
                            for l_o, ct, dw in act_deltas:
                                b_sub = base_down_fp32[l_o][:, ct]
                                upd = (b_sub + dw.detach()).to(torch.bfloat16)
                                down_params[l_o][:, ct] = upd
                                l2_sq += float((upd.float() - b_sub).double().pow(2).sum().item())
                                snaps.append((l_o, ct.detach().clone(), upd.detach().clone()))
                            dv_preds = wrapper.forward_last_logits(enc_dv).argmax(dim=-1)
                            dv_ev = score_split(dv_preds, base_dv_preds, keep_dv, t_dv12, 4)
                            f_cands.append({"budget_k": int(b_k), "step": int(step), "l2": float(math.sqrt(l2_sq)), "dev": dv_ev, "_snaps": snaps})
                            for l_o, bw in enumerate(base_down_fp32):
                                down_params[l_o].copy_(bw.to(torch.bfloat16))
                        for l_o, ct, dw in act_deltas:
                            handles.append(
                                down_mods[l_o].register_forward_hook(
                                    (lambda ci, dp: lambda _m, inp, out: out + (inp[0][..., ci].float() @ dp.T).to(out.dtype))(ct, dw)
                                )
                            )
            finally:
                for h in handles:
                    h.remove()

        best_f_by_k = [max((c for c in f_cands if c["budget_k"] == k), key=dev_sort_key) for k in e22.BUDGETS]
        f_list = []
        for c in best_f_by_k:
            snaps = c.pop("_snaps")
            with torch.no_grad():
                for l_o, bw in enumerate(base_down_fp32):
                    down_params[l_o].copy_(bw.to(torch.bfloat16))
                for l_o, ct, upd in snaps:
                    down_params[l_o][:, ct] = upd
                te_preds = wrapper.forward_last_logits(enc_te).argmax(dim=-1)
                c["test"] = score_split(te_preds, base_te_preds, keep_te, t_te18, 6)
                c["success"] = bool(c["test"]["success"])
                f_list.append(c)
        for c in f_cands:
            c.pop("_snaps", None)

        f_dev_pick = next((r for r in f_list if r["dev"]["success"]), None)
        with torch.no_grad():
            for l_o, bw in enumerate(base_down_fp32):
                down_params[l_o].copy_(bw.to(torch.bfloat16))
        if f_dev_pick is not None:
            # Re-evaluate free-form greedy multi-token generation at dev-selected budget
            chosen_k = f_dev_pick["budget_k"]
            # Re-run exact chosen_k for f_dev_pick["step"] steps to evaluate multi-token greedy free generation
            cols_by_l = [[] for _ in range(n_act)]
            for fi in order[:chosen_k]:
                cols_by_l[int(fi) // n_per_layer].append(int(fi) % n_per_layer)
            act_deltas, handles = [], []
            for l_o, cols in enumerate(cols_by_l):
                if cols:
                    ct = torch.tensor(cols, dtype=torch.long, device=dev)
                    dw = torch.zeros((out_dim, len(cols)), dtype=torch.float32, device=dev, requires_grad=True)
                    act_deltas.append((l_o, ct, dw))
                    handles.append(
                        down_mods[l_o].register_forward_hook(
                            (lambda ci, dp: lambda _m, inp, out: out + (inp[0][..., ci].float() @ dp.T).to(out.dtype))(ct, dw)
                        )
                    )
            opt2 = torch.optim.Adam([dw for _, _, dw in act_deltas], lr=lr_col)
            try:
                for _ in range(f_dev_pick["step"]):
                    opt2.zero_grad(set_to_none=True)
                    lg_e = wrapper.forward_last_logits(enc_tr, ed_idx, batch_size=64).float()
                    (F.cross_entropy(lg_e, ed_targets, reduction="none") * ed_weights).sum().backward()
                    opt2.step()
            finally:
                for h in handles:
                    h.remove()
            with torch.no_grad():
                for l_o, ct, dw in act_deltas:
                    down_params[l_o][:, ct] = (base_down_fp32[l_o][:, ct] + dw.detach()).to(torch.bfloat16)
            fg_words = wrapper.greedy_first_words(te_t_prompts)
            fg_acc = sum(1 for a in range(3) for t_i in range(6) if fg_words[6 * a + t_i].startswith(pkg_words[a][:4])) / 18.0
            with torch.no_grad():
                for l_o, bw in enumerate(base_down_fp32):
                    down_params[l_o].copy_(bw.to(torch.bfloat16))
        else:
            fg_acc = 0.0

        editors_out["fisher_col"]["edits"][arm_name] = f_list
        editors_out["fisher_col"]["ranks"][arm_name] = next((i for i, r in enumerate(f_list) if r["success"]), 6)
        editors_out["fisher_col"]["dev_selected"][arm_name] = {
            "dev_passed": f_dev_pick is not None,
            "selected_k": f_dev_pick["budget_k"] if f_dev_pick is not None else None,
            "test_success": bool(f_dev_pick["success"]) if f_dev_pick is not None else False,
            "free_gen_word_acc": round(float(fg_acc), 5),
        }

        # --- Editors 2 & 3: Closed-form rank-K MEMIT and AlphaEdit ---
        for ed_key, qr_factors in (("memit_kv", memit_qr), ("alphaedit_kv", alpha_qr)):
            factors = e22.compute_kv_layer_factors_from_qr(qr_factors, arm_kv_deltas[arm_name])
            comp_pool = []
            for l_o, (_u, s_vec, _vt) in enumerate(factors):
                for r_i, sv in enumerate(s_vec):
                    if sv > 1e-12:
                        comp_pool.append((float(sv), l_o, r_i))
            comp_pool.sort(key=lambda t: (-t[0], t[1], t[2]))

            kv_cands = []
            for b_k in e22.BUDGETS:
                by_l = [[] for _ in range(n_act)]
                for _, l_o, r_i in comp_pool[:b_k]:
                    by_l[l_o].append(r_i)
                n_layers_used = max(sum(1 for r_idx in by_l if r_idx), 1)
                layer_scale = float(n_act) / float(n_layers_used)
                unit_dw = {}
                for l_o, r_idx in enumerate(by_l):
                    if r_idx:
                        u_m, s_v, vt_m = factors[l_o]
                        dw_np = layer_scale * ((u_m[:, r_idx] * s_v[r_idx][None, :]) @ vt_m[r_idx, :])
                        unit_dw[l_o] = torch.from_numpy(dw_np.astype(np.float32)).to(dev)
                for g_i, alpha in enumerate(e22.KV_GAINS, 1):
                    with torch.no_grad():
                        l2_sq, snap_f = 0.0, {}
                        for l_o, bw in enumerate(base_down_fp32):
                            if l_o in unit_dw:
                                upd = (bw + float(alpha) * unit_dw[l_o]).to(torch.bfloat16)
                                down_params[l_o].copy_(upd)
                                l2_sq += float((upd.float() - bw).double().pow(2).sum().item())
                                snap_f[l_o] = upd.detach().clone()
                            else:
                                down_params[l_o].copy_(bw.to(torch.bfloat16))
                        dv_preds = wrapper.forward_last_logits(enc_dv).argmax(dim=-1)
                        dv_ev = score_split(dv_preds, base_dv_preds, keep_dv, t_dv12, 4)
                        kv_cands.append({"budget_k": int(b_k), "step": g_i, "alpha": float(alpha), "l2": float(math.sqrt(l2_sq)), "dev": dv_ev, "_snap": snap_f})
                        for l_o, bw in enumerate(base_down_fp32):
                            down_params[l_o].copy_(bw.to(torch.bfloat16))

            best_kv_by_k = [max((c for c in kv_cands if c["budget_k"] == k), key=dev_sort_key) for k in e22.BUDGETS]
            kv_list = []
            kv_dev_snaps = {}
            for c in best_kv_by_k:
                sn = c.pop("_snap")
                kv_dev_snaps[c["budget_k"]] = sn
                with torch.no_grad():
                    for l_o, bw in enumerate(base_down_fp32):
                        down_params[l_o].copy_(sn[l_o] if l_o in sn else bw.to(torch.bfloat16))
                    te_preds = wrapper.forward_last_logits(enc_te).argmax(dim=-1)
                    c["test"] = score_split(te_preds, base_te_preds, keep_te, t_te18, 6)
                    c["success"] = bool(c["test"]["success"])
                    kv_list.append(c)
            for c in kv_cands:
                c.pop("_snap", None)

            kv_pick = next((r for r in kv_list if r["dev"]["success"]), None)
            if kv_pick is not None:
                sn_p = kv_dev_snaps[kv_pick["budget_k"]]
                with torch.no_grad():
                    for l_o, bw in enumerate(base_down_fp32):
                        down_params[l_o].copy_(sn_p[l_o] if l_o in sn_p else bw.to(torch.bfloat16))
                fg_w = wrapper.greedy_first_words(te_t_prompts)
                kv_fg = sum(1 for a in range(3) for t_i in range(6) if fg_w[6 * a + t_i].startswith(pkg_words[a][:4])) / 18.0
            else:
                kv_fg = 0.0
            with torch.no_grad():
                for l_o, bw in enumerate(base_down_fp32):
                    down_params[l_o].copy_(bw.to(torch.bfloat16))

            editors_out[ed_key]["edits"][arm_name] = kv_list
            editors_out[ed_key]["ranks"][arm_name] = next((i for i, r in enumerate(kv_list) if r["success"]), 6)
            editors_out[ed_key]["dev_selected"][arm_name] = {
                "dev_passed": kv_pick is not None,
                "selected_k": kv_pick["budget_k"] if kv_pick is not None else None,
                "test_success": bool(kv_pick["success"]) if kv_pick is not None else False,
                "free_gen_word_acc": round(float(kv_fg), 5),
            }

    return {
        "trial_id": tr["trial_id"],
        "city": city,
        "source_country": tr["source_country"],
        "old_answers": tr["old_answers"],
        "S_coh": tr["S_coh"],
        "S_mix": tr["S_mix"],
        "admissible": admissible,
        "dev_attr_base": dv_attr_base,
        "test_attr_base": te_attr_base,
        "preedit": {
            "arms": arm_preedit,
            "pair_scores_coh_cheaper": pair_scores_coh_cheaper,
            "pair_signs_coh_cheaper": pair_signs_coh_cheaper,
            "within_cos_coh_minus_mix": float(arm_preedit["S_coh"]["within_cos_mean"] - arm_preedit["S_mix"]["within_cos_mean"]),
        },
        "editors": editors_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=tuple(MODEL_SPECS.keys()), required=True)
    ap.add_argument("--phase", choices=("dev", "main"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    lock_sha = e22.verify_protocol_lock(HERE)
    e22.configure_determinism(strict=True)
    e22.verify_exclusive_gpus()
    device = torch.device("cuda:0")
    args.out.mkdir(parents=True, exist_ok=True)

    wrapper = UnifiedCausalLMWrapper(args.model, device, check_donor_ring=True)
    base_down_fp32 = [wrapper.down_module(l).weight.detach().float().clone() for l in wrapper.active_layers]
    global_rules = build_global_country_rule_prompts()
    trials = build_city_trials(args.phase)

    if args.phase == "dev":
        aa_path = args.out / f"e19_{args.model}_aa.json"
        if not aa_path.exists():
            h1 = e22.canonical_hash(evaluate_organic_city_trial(wrapper, base_down_fp32, trials, 0, global_rules))
            h2 = e22.canonical_hash(evaluate_organic_city_trial(wrapper, base_down_fp32, trials, 0, global_rules))
            assert h1 == h2, f"E19 A/A mismatch on {args.model}: {h1} != {h2}"
            e22.save_json(aa_path, {"passed": True, "model": args.model, "hashes": [h1, h2], "protocol_lock_sha256": lock_sha})
            e22.report_metric(**{f"e19_{args.model}_aa_passed": 1})
            print(f"[E19 A/A PASSED] {args.model} {h1}", flush=True)

    for idx in range(len(trials)):
        city_slug = trials[idx]["city"].lower()
        dst = args.out / f"e19_{args.model}_{args.phase}_{idx:02d}_{city_slug}.json"
        if dst.exists():
            continue
        t0 = time.monotonic()
        rec = evaluate_organic_city_trial(wrapper, base_down_fp32, trials, idx, global_rules)
        dt = round(time.monotonic() - t0, 2)
        rec["seconds"] = dt
        rec["model_key"] = args.model
        e22.save_json(dst, rec)

        f_b = rec["editors"]["fisher_col"]["ranks"]["S_mix"] - rec["editors"]["fisher_col"]["ranks"]["S_coh"]
        m_b = rec["editors"]["memit_kv"]["ranks"]["S_mix"] - rec["editors"]["memit_kv"]["ranks"]["S_coh"]
        a_b = rec["editors"]["alphaedit_kv"]["ranks"]["S_mix"] - rec["editors"]["alphaedit_kv"]["ranks"]["S_coh"]
        e22.report_metric(
            trial_id=idx,
            admissible=int(rec["admissible"]),
            cos_gap=round(rec["preedit"]["within_cos_coh_minus_mix"], 4),
            fisher_B=f_b,
            memit_B=m_b,
            alpha_B=a_b,
            seconds=dt,
        )
        print(
            f"[E19 {args.model} {args.phase}] #{idx:02d} {rec['city']} adm={int(rec['admissible'])} "
            f"dCos={rec['preedit']['within_cos_coh_minus_mix']:+.3f} "
            f"Fisher={rec['editors']['fisher_col']['ranks']} "
            f"MEMIT={rec['editors']['memit_kv']['ranks']} "
            f"AlphaEdit={rec['editors']['alphaedit_kv']['ranks']} ({dt}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
