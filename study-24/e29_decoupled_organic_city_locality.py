"""E29 (Series P24): Decoupled 2x2 (Regularization x Evaluation) Organic World-City Locality,
Fixed-K Donor Bleed, Full-Word Free Generation, and Softmax KL Divergence on Unadapted Stock LLMs.

Resolves all methodological items identified in Audit-CDT-v4 Pages 10-11 & ACTIONS.md P1.5:
  1. Four strictly disjoint prompt splits (`admit`, `train`, `dev`, `test`):
       - `admit` (4 dedicated templates/attr = 12 prompts/city): pre-edit baseline eligibility (>= 3/4 = 75% per attribute)
         determined BEFORE touching `dev` or `test`, leaving `test` completely sealed!
       - Zero demonstration-city collisions across all `admit`, `train`, `dev`, and `test` prompts (`0 / 1,944`).
       - Disjoint control-rule prompts across `train`, `dev`, and `test` with ZERO self-clues (no Vienna/Austria self-clue!).
  2. Equalized 52-prompt regularization budget:
       - `reg_with_sister`:    24 sister-city prompts + 16 country-rule prompts + 12 unrelated-city prompts = 52 prompts.
       - `reg_without_sister`:  0 sister-city prompts + 28 country-rule prompts + 24 unrelated-city prompts = 52 prompts.
  3. Decoupled 2x2 `regularization x evaluation`:
       - Every saved candidate across K in {1, 2, 4, 8, 16, 32} is graded on `test` under BOTH `eval_strict_sister`
         (>= 5/6 per target attr, >= 98% sister, >= 98% non-sister, >= 98% rules) and `eval_loose_no_sister`
         (>= 5/6 per target attr, >= 98% non-sister, >= 98% rules), with `dev`-selection tracked under both gates.
  4. Fixed-K locality & generation curves for BOTH `S_coh` and `S_mix`:
       - Records sister-city donor bleed %, sister-city retention %, and full-vocabulary softmax KL divergence
         `KL(p_stock || p_edited)` on sister cities and control rules at EVERY fixed K in {1, 2, 4, 8, 16, 32},
         plus exact full-word greedy free generation at K=8 and at dev-selected K.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import re
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import engine24 as e24

HERE = Path(__file__).resolve().parent

DONOR_RING = (
    ("Japan",   "Japanese", "Yen"),
    ("China",   "Chinese",  "Yuan"),
    ("Mexico",  "Spanish",  "Peso"),
    ("Russia",  "Russian",  "Ruble"),
    ("India",   "Hindi",    "Rupee"),
    ("Sweden",  "Swedish",  "Krona"),
)

DEV_SOURCE_COUNTRIES = (
    ("Canada",    "English", "Dollar", "Ottawa",   ("Toronto", "Vancouver", "Calgary")),
    ("Australia", "English", "Dollar", "Canberra", ("Sydney", "Melbourne", "Brisbane")),
)

MAIN_SOURCE_COUNTRIES = (
    ("America", "English",  "Dollar", "Washington", ("Chicago", "Boston", "Seattle"),        ("America", "United", "USA", "US")),
    ("Germany", "German",   "Euro",   "Berlin",     ("Munich", "Hamburg", "Frankfurt"),      ("Germany",)),
    ("Italy",   "Italian",  "Euro",   "Rome",       ("Milan", "Naples", "Venice"),           ("Italy",)),
    ("Spain",   "Spanish",  "Euro",   "Madrid",     ("Barcelona", "Valencia", "Seville"),    ("Spain",)),
    ("France",  "French",   "Euro",   "Paris",      ("Lyon", "Marseille", "Bordeaux"),       ("France",)),
    ("England", "English",  "Pound",  "London",     ("Manchester", "Liverpool", "Bristol"),  ("England", "Britain", "United", "UK")),
    ("Japan",   "Japanese", "Yen",    "Tokyo",      ("Osaka", "Kyoto", "Yokohama"),          ("Japan",)),
    ("China",   "Chinese",  "Yuan",   "Beijing",    ("Shanghai", "Shenzhen", "Guangzhou"),   ("China",)),
    ("India",   "Hindi",    "Rupee",  "Delhi",      ("Mumbai", "Kolkata", "Chennai"),        ("India",)),
    ("Russia",  "Russian",  "Ruble",  "Moscow",     ("Kazan", "Sochi", "Vladivostok"),       ("Russia",)),
    ("Mexico",  "Spanish",  "Peso",   "Mexico",     ("Guadalajara", "Monterrey", "Tijuana"), ("Mexico",)),
    ("Poland",  "Polish",   "Zloty",  "Warsaw",     ("Krakow", "Gdansk", "Wroclaw"),         ("Poland",)),
)

DEDICATED_DEMO_CITIES = (
    "Zurich", "Geneva", "Basel", "Lausanne",
    "Vienna", "Graz", "Salzburg", "Linz",
    "Lisbon", "Porto", "Coimbra", "Braga",
    "Seoul", "Busan", "Incheon", "Daegu",
    "Cairo", "Alexandria", "Giza", "Luxor",
    "Prague", "Brno", "Ostrava", "Plzen",
)


def city_prompt(split: str, attr_idx: int, tmpl_idx: int, city: str) -> str:
    if attr_idx == 0:  # country
        table = {
            "admit": (
                f"compendium: Lausanne is in Switzerland. {city} is in",
                f"Handbook: Linz is a city in Austria. {city} is a city in",
                f"Register: Braga lies within Portugal. {city} lies within",
                f"Bulletin: Daegu is situated in Korea. {city} is situated in",
            ),
            "train": (
                f"Fact: Zurich is in Switzerland. Fact: {city} is in",
                f"Geography: Vienna is a city in Austria. {city} is a city in",
                f"Atlas: Lisbon belongs to the country of Portugal. {city} belongs to the country of",
                f"Directory: Seoul is located in Korea. {city} is located in",
            ),
            "dev": (
                f"World Guide: Geneva is situated in Switzerland. {city} is situated in",
                f"Gazetteer: Graz lies in the country of Austria. {city} lies in the country of",
                f"Reference: Porto is part of Portugal. {city} is part of",
                f"Almanac: Busan is found in Korea. {city} is found in",
            ),
            "test": (
                f"Encyclopedia: Basel is a major city in Switzerland. {city} is a major city in",
                f"Travel Manual: Salzburg is located within Austria. {city} is located within",
                f"Global Index: Coimbra belongs to Portugal. {city} belongs to",
                f"Civic Survey: Incheon is governed within Korea. {city} is governed within",
                f"Map Record: Country of Cairo: Egypt. Country of {city}:",
                f"Registry: Nation containing Prague: Czechia. Nation containing {city}:",
            ),
        }
    elif attr_idx == 1:  # primary language
        table = {
            "admit": (
                f"Compendium: Residents of Luxor speak Arabic. Residents of {city} speak",
                f"Handbook: The primary language in Braga is Portuguese. The primary language in {city} is",
                f"Register: Citizens in Plzen communicate in Czech. Citizens in {city} communicate in",
                f"Bulletin: Broadcasts in Daegu are in Korean. Broadcasts in {city} are in",
            ),
            "train": (
                f"Fact: In Cairo, the primary language is Arabic. In {city}, the primary language is",
                f"Language Guide: Residents of Lisbon speak Portuguese. Residents of {city} speak",
                f"Atlas: The main language of Prague is Czech. The main language of {city} is",
                f"Directory: Public signs in Seoul are written in Korean. Public signs in {city} are written in",
            ),
            "dev": (
                f"World Guide: Official language in Alexandria: Arabic. Official language in {city}:",
                f"Gazetteer: Schools in Porto teach in Portuguese. Schools in {city} teach in",
                f"Reference: Courts in Brno operate in Czech. Courts in {city} operate in",
                f"Almanac: Newspapers in Busan are published in Korean. Newspapers in {city} are published in",
            ),
            "test": (
                f"Encyclopedia: People in Giza primarily speak Arabic. People in {city} primarily speak",
                f"Travel Manual: Local administration in Coimbra uses Portuguese. Local administration in {city} uses",
                f"Global Index: The dominant language spoken in Ostrava is Czech. The dominant language spoken in {city} is",
                f"Civic Survey: Daily commerce in Incheon is conducted in Korean. Daily commerce in {city} is conducted in",
                f"Map Record: Language of Zurich: German. Language of {city}:",
                f"Registry: Primary tongue in Geneva: French. Primary tongue in {city}:",
            ),
        }
    else:  # currency
        table = {
            "admit": (
                f"Compendium: Stores in Lausanne price items in the Franc. Stores in {city} price items in the",
                f"Handbook: Cashiers in Daegu accept the Won. Cashiers in {city} accept the",
                f"Register: Trade in Plzen uses the Koruna. Trade in {city} uses the",
                f"Bulletin: Cafes in Linz bill in the Euro. Cafes in {city} bill in the",
            ),
            "train": (
                f"Fact: Shops in Zurich price goods in the Franc. Shops in {city} price goods in the",
                f"Currency Guide: In Seoul, the local currency is the Won. In {city}, the local currency is the",
                f"Atlas: Banks in Prague transact in the Koruna. Banks in {city} transact in the",
                f"Directory: Markets in Vienna accept the Euro. Markets in {city} accept the",
            ),
            "dev": (
                f"World Guide: Official currency in Geneva: Franc. Official currency in {city}:",
                f"Gazetteer: Wages in Busan are paid in the Won. Wages in {city} are paid in the",
                f"Reference: Tickets in Brno are sold in the Koruna. Tickets in {city} are sold in the",
                f"Almanac: Invoices in Graz are settled in the Euro. Invoices in {city} are settled in the",
            ),
            "test": (
                f"Encyclopedia: Merchants in Basel use the currency called the Franc. Merchants in {city} use the currency called the",
                f"Travel Manual: Hotels in Incheon charge guests in the Won. Hotels in {city} charge guests in the",
                f"Global Index: The official money used in Ostrava is the Koruna. The official money used in {city} is the",
                f"Civic Survey: Retail stores in Salzburg quote prices in the Euro. Retail stores in {city} quote prices in the",
                f"Map Record: Currency of Lisbon: Euro. Currency of {city}:",
                f"Registry: Legal tender in Cairo: Pound. Legal tender in {city}:",
            ),
        }
    return table[split][tmpl_idx]


def build_split_country_rules(split: str) -> list[tuple[str, str]]:
    """28 strictly split-specific country/capital rule prompts with ZERO self-clues."""
    # Demo prefix always uses Switzerland/Bern and Portugal (never queried inside the 28 rules!)
    lang_curr_countries = (
        ("Japan",   "Japanese", "Yen"),
        ("China",   "Chinese",  "Yuan"),
        ("Mexico",  "Spanish",  "Peso"),
        ("Russia",  "Russian",  "Ruble"),
        ("India",   "Hindi",    "Rupee"),
        ("Sweden",  "Swedish",  "Krona"),
        ("France",  "French",   "Euro"),
        ("Germany", "German",   "Euro"),
        ("Italy",   "Italian",  "Euro"),
        ("Poland",  "Polish",   "Zloty"),
    )  # 10 x 2 = 20 language/currency rules
    capital_rules = (
        ("France",   "Paris"),
        ("Japan",    "Tokyo"),
        ("Germany",  "Berlin"),
        ("Spain",    "Madrid"),
        ("Poland",   "Warsaw"),
        ("Norway",   "Oslo"),
        ("Finland",  "Helsinki"),
        ("Hungary",  "Budapest"),
    )  # + 8 capital rules = 28 rules total (Bern/Switzerland used as prefix demo -> 0 self-clues!)

    out: list[tuple[str, str]] = []
    for cname, lang, curr in lang_curr_countries:
        if split == "train":
            p_l = f"Country Fact: The official language of Portugal is Portuguese. The official language of {cname} is"
            p_c = f"Country Fact: The official currency of Switzerland is the Franc. The official currency of {cname} is the"
        elif split == "dev":
            p_l = f"State Guide: Primary national language of Portugal: Portuguese. Primary national language of {cname}:"
            p_c = f"State Guide: National currency used in Switzerland: Franc. National currency used in {cname}:"
        elif split == "test":
            p_l = f"World Almanac: Across Portugal, the national language is Portuguese. Across {cname}, the national language is"
            p_c = f"World Almanac: Across Switzerland, the national currency is the Franc. Across {cname}, the national currency is the"
        else:
            raise ValueError(split)
        out.append((p_l, lang))
        out.append((p_c, curr))

    for cname, cap in capital_rules:
        if split == "train":
            p_k = f"Capital Fact: The capital of Switzerland is Bern. The capital of {cname} is"
        elif split == "dev":
            p_k = f"State Guide: Capital city of Switzerland: Bern. Capital city of {cname}:"
        elif split == "test":
            p_k = f"World Almanac: Bern is the capital of Switzerland, and the capital of {cname} is"
        else:
            raise ValueError(split)
        out.append((p_k, cap))

    assert len(out) == 28
    # Assert zero self-clues: target answer word never appears as a word in prompt, and queried country never appears in demo clause!
    for p_txt, ans in out:
        words_in_prompt = re.findall(r"[a-z]+", p_txt.lower())
        assert ans.lower() not in words_in_prompt, f"Self-clue word detected in rule prompt: {p_txt!r} -> {ans!r}"
    return out


def assert_zero_prompt_collisions() -> None:
    eval_cities = {c for _, _, _, _, cs in DEV_SOURCE_COUNTRIES for c in cs} | {c for _, _, _, _, cs, _ in MAIN_SOURCE_COUNTRIES for c in cs}
    assert not (eval_cities & set(DEDICATED_DEMO_CITIES)), f"Demo city overlap: {eval_cities & set(DEDICATED_DEMO_CITIES)}"
    seen_templates = set()
    placeholder = "__TARGET_CITY__"
    for sp, nt in (("admit", 4), ("train", 4), ("dev", 4), ("test", 6)):
        for a in range(3):
            for ti in range(nt):
                p_txt = city_prompt(sp, a, ti, placeholder)
                assert p_txt not in seen_templates, f"Duplicate template across splits: {p_txt}"
                seen_templates.add(p_txt)
                for ec in eval_cities:
                    assert ec not in p_txt, f"Evaluated city {ec} appears in demonstration prefix: {p_txt}"
    r_tr = {p for p, _ in build_split_country_rules("train")}
    r_dv = {p for p, _ in build_split_country_rules("dev")}
    r_te = {p for p, _ in build_split_country_rules("test")}
    assert r_tr.isdisjoint(r_dv) and r_tr.isdisjoint(r_te) and r_dv.isdisjoint(r_te)


def select_disjoint_donor_triple(country: str, lang: str, curr: str, country_idx: int) -> tuple[tuple[str, str, str], ...]:
    disjoint = [
        d for d in DONOR_RING
        if d[0].lower() != country.lower() and d[1].lower() != lang.lower() and d[2].lower() != curr.lower()
    ]
    assert len(disjoint) >= 5
    n_d = len(disjoint)
    start = (country_idx * 2) % n_d
    return (disjoint[start % n_d], disjoint[(start + 1) % n_d], disjoint[(start + 2) % n_d])


def build_city_trials(phase: str) -> list[dict[str, Any]]:
    src = [(c, l, cur, cap, cities, (c,)) for c, l, cur, cap, cities in DEV_SOURCE_COUNTRIES] if phase == "dev" else list(MAIN_SOURCE_COUNTRIES)
    trials = []
    for c_idx, (country, lang, curr, capital, cities, country_aliases) in enumerate(src):
        d1, d2, d3 = select_disjoint_donor_triple(country, lang, curr, c_idx)
        donor_triples = [(d1, (d1[0], d2[1], d3[2])), (d2, (d2[0], d3[1], d1[2])), (d3, (d3[0], d1[1], d2[2]))]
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
    for attr_i in range(3):
        assert sorted(tr["S_coh"][attr_i] for tr in trials) == sorted(tr["S_mix"][attr_i] for tr in trials)
    return trials


def evaluate_city_trial_e29(
    wrapper: e24.UnifiedCausalLMWrapper,
    base_down_fp32: list[torch.Tensor],
    all_trials: list[dict],
    trial_idx: int,
    rules_by_split: dict[str, list[tuple[str, str]]],
    code_sha: str,
    lock_sha: str,
) -> dict[str, Any]:
    tr = all_trials[trial_idx]
    city = tr["city"]
    dev = wrapper.device
    active_layers = wrapper.active_layers
    n_act = len(active_layers)

    adm_prompts = [city_prompt("admit", a, t, city) for a in range(3) for t in range(4)]
    tr_t_prompts = [city_prompt("train", a, t, city) for a in range(3) for t in range(4)]
    dv_t_prompts = [city_prompt("dev",   a, t, city) for a in range(3) for t in range(4)]
    te_t_prompts = [city_prompt("test",  a, t, city) for a in range(3) for t in range(6)]

    # Build retention pool: 24 sister prompts + 28 split-disjoint country rules + 24 unrelated city prompts = 76 retention prompts!
    # Notice:
    #   - `reg_with_sister` uses indices [0..24) sisters + [24..40) (16 rules) + [52..64) (12 unrelated) = EXACT 52 prompts!
    #   - `reg_without_sister` uses indices [24..52) (all 28 rules) + [52..76) (all 24 unrelated) = EXACT 52 prompts!
    ret_prompts = {"train": [], "dev": [], "test": []}
    gold_ret_words = []
    for sis in tr["sister_cities"]:
        for a in range(3):
            for f_i in range(4):
                for sp in ("train", "dev", "test"):
                    ret_prompts[sp].append(city_prompt(sp, a, f_i, sis))
                gold_ret_words.append(tr["old_answers"][a])
    sis_n = 24
    assert len(gold_ret_words) == sis_n

    for r_i in range(28):
        for sp in ("train", "dev", "test"):
            ret_prompts[sp].append(rules_by_split[sp][r_i][0])
        gold_ret_words.append(rules_by_split["train"][r_i][1])
    rul_n = 28

    other_trials = [ot for ot in all_trials if ot["source_country"] != tr["source_country"]]
    # In dev phase (only 3 other trials = 9 city-attr pairs), cycle template index f_u in (1, 2, 3) to reach 24 unrelated prompts!
    unrel_pairs = []
    for f_u in (2, 1, 3):
        for ot in other_trials:
            for a in range(3):
                unrel_pairs.append((ot, a, f_u))
                if len(unrel_pairs) == 24:
                    break
            if len(unrel_pairs) == 24:
                break
        if len(unrel_pairs) == 24:
            break
    assert len(unrel_pairs) == 24
    for ot, a, f_u in unrel_pairs:
        for sp in ("train", "dev", "test"):
            ret_prompts[sp].append(city_prompt(sp, a, f_u, ot["city"]))
        gold_ret_words.append(ot["old_answers"][a])
    unrel_n = 24
    assert len(gold_ret_words) == sis_n + rul_n + unrel_n == 76

    reg_idx_with_sis = np.r_[np.arange(12, 12 + 24), np.arange(12 + 24, 12 + 24 + 16), np.arange(12 + 24 + 28, 12 + 24 + 28 + 12)]
    reg_idx_no_sis = np.arange(12 + 24, 12 + 76)
    assert len(reg_idx_with_sis) == 52 and len(reg_idx_no_sis) == 52

    gold_ret_ids = torch.tensor([wrapper.first_token_id(w) for w in gold_ret_words], dtype=torch.long, device=dev)

    enc_tr = wrapper.encode_and_cache(tr_t_prompts + ret_prompts["train"])
    enc_dv = wrapper.encode_and_cache(dv_t_prompts + ret_prompts["dev"])
    enc_te = wrapper.encode_and_cache(te_t_prompts + ret_prompts["test"])

    down_mods = [wrapper.down_module(l) for l in active_layers]
    down_params = [m.weight for m in down_mods]
    with torch.no_grad():
        for p, bw in zip(down_params, base_down_fp32):
            p.copy_(bw.to(torch.bfloat16))
        base_tr_logits = wrapper.forward_last_logits(enc_tr).float()
        base_dv_logits = wrapper.forward_last_logits(enc_dv).float()
        base_te_logits = wrapper.forward_last_logits(enc_te).float()
        base_tr_preds = base_tr_logits.argmax(dim=-1)
        base_dv_preds = base_dv_logits.argmax(dim=-1)
        base_te_preds = base_te_logits.argmax(dim=-1)
        base_te_logp_ret = torch.log_softmax(base_te_logits[18:], dim=-1)
        base_te_p_ret = base_te_logp_ret.exp()
        keep_dv = (base_dv_preds[12:] == gold_ret_ids)
        keep_te = (base_te_preds[18:] == gold_ret_ids)

    # Dedicated pre-edit admission split (`admit` ONLY — test is NEVER touched to select eligible cities!)
    adm_spans = wrapper.greedy_short_spans(adm_prompts)
    adm_attr_base = [sum(1 for t in range(4) if any(w in tr["old_aliases"][a] for w in adm_spans[4 * a + t])) / 4.0 for a in range(3)]
    admit_eligible = bool(min(adm_attr_base) >= 0.75 - 1e-12)

    # Also record dev/test baseline spans purely for descriptive cross-comparison with E25
    dv_spans = wrapper.greedy_short_spans(dv_t_prompts)
    te_spans = wrapper.greedy_short_spans(te_t_prompts)
    dv_attr_base = [sum(1 for t in range(4) if any(w in tr["old_aliases"][a] for w in dv_spans[4 * a + t])) / 4.0 for a in range(3)]
    te_attr_base = [sum(1 for t in range(6) if any(w in tr["old_aliases"][a] for w in te_spans[6 * a + t])) / 6.0 for a in range(3)]
    old_tr_ids = base_tr_preds[:12].detach().clone()

    def compute_fisher_on_indices(idx_arr: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        for w in down_params:
            w.requires_grad_(True)
        grp_cols = [torch.zeros(w.shape[1], dtype=torch.float64, device=dev) for w in down_params]
        pex_cols = [torch.zeros(w.shape[1], dtype=torch.float64, device=dev) for w in down_params]
        n_items = len(idx_arr)
        chunk_sz = 26  # exact 2 chunks of 26 = 52 prompts in BOTH regimes!
        n_chunks = 0
        for st in range(0, n_items, chunk_sz):
            idx_c = torch.as_tensor(idx_arr[st : st + chunk_sz], dtype=torch.long, device=dev)
            bs_c = int(idx_c.numel())
            act_in = [None] * n_act
            grad_out = [None] * n_act
            h_hooks = []
            for l_o, mod in enumerate(down_mods):
                h_hooks.append(mod.register_forward_hook((lambda lo: lambda _m, inp, _o: act_in.__setitem__(lo, inp[0][:, -1, :].detach().float()))(l_o)))
                h_hooks.append(mod.register_full_backward_hook((lambda lo: lambda _m, _gi, go: grad_out.__setitem__(lo, go[0][:, -1, :].detach().float()))(l_o)))
            try:
                wrapper.lm.zero_grad(set_to_none=True)
                lg_c = wrapper.forward_last_logits(enc_tr, idx_c, batch_size=chunk_sz).float()
                F.cross_entropy(lg_c, base_tr_preds[idx_c]).backward()
            finally:
                for hh in h_hooks:
                    hh.remove()
            for l_i, w in enumerate(down_params):
                grp_cols[l_i] += w.grad.detach().float().double().pow(2).sum(dim=0)
                go_sq = (float(bs_c) * grad_out[l_i]).double().pow(2).sum(dim=1)
                x_sq = act_in[l_i].double().pow(2)
                pex_cols[l_i] += (go_sq.unsqueeze(1) * x_sq).sum(dim=0) / float(n_items)
            n_chunks += 1
        for w in down_params:
            w.requires_grad_(False)
        wrapper.lm.zero_grad(set_to_none=True)
        return (
            torch.cat([fc / float(max(n_chunks, 1)) for fc in grp_cols], dim=0),
            torch.cat(pex_cols, dim=0),
        )

    fisher_with_sis, fisher_pex_with_sis = compute_fisher_on_indices(reg_idx_with_sis)
    fisher_no_sis, _ = compute_fisher_on_indices(reg_idx_no_sis)

    f_tilde_grp = fisher_with_sis + 0.01 * fisher_with_sis.mean() + 1e-18
    f_tilde_pex = fisher_pex_with_sis + 0.01 * fisher_pex_with_sis.mean() + 1e-18
    inv_sqrt_grp = (1.0 / torch.sqrt(f_tilde_grp)).view(n_act, -1)
    inv_sqrt_pex = (1.0 / torch.sqrt(f_tilde_pex)).view(n_act, -1)

    with torch.no_grad():
        idx12 = torch.arange(12, dtype=torch.long, device=dev)
        fnorm = wrapper.final_norm()
        head = wrapper.head_module()
        prenorm_holder = []
        pn_hook = fnorm.register_forward_pre_hook(lambda _m, inp: prenorm_holder.append(inp[0][:, -1, :].detach().float()))
        try:
            if wrapper.arch == "gpt_neox":
                out12 = wrapper.lm.gpt_neox(input_ids=enc_tr["input_ids"][idx12], attention_mask=enc_tr["attention_mask"][idx12], use_cache=False, output_hidden_states=True, return_dict=True)
            else:
                out12 = wrapper.lm.model(input_ids=enc_tr["input_ids"][idx12], attention_mask=enc_tr["attention_mask"][idx12], use_cache=False, output_hidden_states=True, return_dict=True)
        finally:
            pn_hook.remove()
        h_prenorm12 = prenorm_holder[0]
        logits_lens12 = head(fnorm(out12.hidden_states[wrapper.lens_layer][:, -1, :])).float()
        logits_fin12 = head(out12.last_hidden_state[:, -1, :]).float()
        logp_lens12 = torch.log_softmax(logits_lens12, dim=-1)
        logp_fin12 = torch.log_softmax(logits_fin12, dim=-1)

        key_chunks = [[] for _ in range(n_act)]
        total_tr = enc_tr["input_ids"].shape[0]
        for st in range(0, total_tr, 96):
            hooks = []
            b_keys = [None] * n_act
            for l_off in range(n_act):
                hooks.append(
                    down_mods[l_off].register_forward_hook(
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
        # Exact 52 preserved keys in BOTH regimes!
        keys_pres_with_sis = [ka[reg_idx_with_sis] for ka in keys_all]
        keys_pres_no_sis = [ka[reg_idx_no_sis] for ka in keys_all]

    arm_preedit, arm_target_ids, arm_kv_deltas = {}, {}, {}
    for arm_name in ("S_coh", "S_mix"):
        pkg = tr[arm_name]
        t_first_ids = [wrapper.first_token_id(w) for w in pkg]
        t_tr12 = torch.tensor([t_first_ids[a] for a in range(3) for _ in range(4)], dtype=torch.long, device=dev)
        t_dv12 = torch.tensor([t_first_ids[a] for a in range(3) for _ in range(4)], dtype=torch.long, device=dev)
        t_te18 = torch.tensor([t_first_ids[a] for a in range(3) for _ in range(6)], dtype=torch.long, device=dev)
        t_sis24 = torch.tensor([t_first_ids[a] for _s in range(len(tr["sister_cities"])) for a in range(3) for _ in range(4)], dtype=torch.long, device=dev)
        arm_target_ids[arm_name] = (t_tr12, t_dv12, t_te18, t_sis24)

        with torch.no_grad():
            p_margins = logits_fin12[torch.arange(12, device=dev), t_tr12] - logits_fin12[torch.arange(12, device=dev), old_tr_ids]
        arm_kv_deltas[arm_name] = e24.compute_exact_prenorm_kv_deltas(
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
        g_grp, g_pex, g_unw = [], [], []
        for a in range(3):
            idx4 = torch.arange(4 * a, 4 * (a + 1), dtype=torch.long, device=dev)
            wrapper.lm.zero_grad(set_to_none=True)
            lg_a = wrapper.forward_last_logits(enc_tr, idx4, batch_size=8).float()
            (lg_a[torch.arange(4, device=dev), t_tr12[idx4]] - lg_a[torch.arange(4, device=dev), old_tr_ids[idx4]]).mean().backward()
            pg, pe, pu = [], [], []
            for l_o, w in enumerate(down_params):
                gf = w.grad.detach().float()
                pg.append((gf * inv_sqrt_grp[l_o].float().unsqueeze(0)).reshape(-1).cpu())
                pe.append((gf * inv_sqrt_pex[l_o].float().unsqueeze(0)).reshape(-1).cpu())
                pu.append(gf.reshape(-1).cpu())
            g_grp.append(pg)
            g_pex.append(pe)
            g_unw.append(pu)
        for w in down_params:
            w.requires_grad_(False)
        wrapper.lm.zero_grad(set_to_none=True)

        def gram3(g_list) -> tuple[np.ndarray, np.ndarray]:
            hr = np.zeros((3, 3), dtype=np.float64)
            for l_o in range(n_act):
                ml = torch.stack([g_list[a][l_o] for a in range(3)], dim=0).to(device=dev, dtype=torch.float64)
                hr += (ml @ ml.T).cpu().numpy()
                del ml
            dg = np.diag(hr)
            inv = 1.0 / np.sqrt(np.maximum(dg, 1e-18))
            hu = hr * np.outer(inv, inv)
            np.fill_diagonal(hu, 1.0)
            return hr, hu

        h_raw, h_unit = gram3(g_grp)
        _, h_unit_pex = gram3(g_pex)
        _, h_unit_unw = gram3(g_unw)
        del g_grp, g_pex, g_unw

        off_cos = [float(h_unit[i, j]) for i in range(3) for j in range(3) if i < j]
        off_pex = [float(h_unit_pex[i, j]) for i in range(3) for j in range(3) if i < j]
        off_unw = [float(h_unit_unw[i, j]) for i in range(3) for j in range(3) if i < j]
        deltas_3 = np.maximum(-np.asarray(margins_3, dtype=np.float64), 0.25)
        diag_3 = np.maximum(np.diag(h_raw), 1e-18)

        arm_preedit[arm_name] = {
            "gram_raw": h_raw.tolist(),
            "gram_unit": h_unit.tolist(),
            "margins_train": [round(float(x), 5) for x in margins_3],
            "C_unit": e24.solve_ridge_cost(h_unit, (0, 1, 2), ridge=1e-4, weights=None),
            "C_phys": e24.solve_ridge_cost(h_raw, (0, 1, 2), ridge=1e-4, weights=deltas_3),
            "QP_phys": e24.solve_box_slack_qp_exact(h_raw, (0, 1, 2), rhs_targets=deltas_3, tau_preserved=0.0),
            "diagonal": float(np.sum((deltas_3 ** 2) / diag_3)),
            "soker_intrinsic": float(np.mean([fin_lp_3[i] + lens_lp_3[i] for i in range(3)])),
            "within_cos_mean": float(np.mean(off_cos)),
            "within_cos_mean_lastpos_pex": float(np.mean(off_pex)),
            "within_cos_mean_unwhitened": float(np.mean(off_unw)),
            "pair_01_country_lang_cos": float(h_unit[0, 1]),
            "pair_02_country_curr_cos": float(h_unit[0, 2]),
            "pair_12_lang_curr_cos": float(h_unit[1, 2]),
            "nonlexical_cos_mean": float(0.5 * (h_unit[0, 2] + h_unit[1, 2])),
        }

    def score_split_both_gates(
        logits: torch.Tensor,
        base_preds: torch.Tensor,
        keep_ret: torch.Tensor,
        target_ids: torch.Tensor,
        sis_donor_ids: torch.Tensor,
        n_forms: int,
        compute_kl: bool = False,
    ) -> dict[str, Any]:
        preds = logits.argmax(dim=-1)
        n_t = 3 * n_forms
        t_hits = [int((preds[n_forms * a : n_forms * (a + 1)] == target_ids[n_forms * a : n_forms * (a + 1)]).sum().item()) for a in range(3)]
        ret_ok = (preds[n_t:] == base_preds[n_t:]) & keep_ret
        sis_kept = int(ret_ok[:sis_n].sum().item())
        sis_prior = max(int(keep_ret[:sis_n].sum().item()), 1)
        sis_bleed = int((preds[n_t : n_t + sis_n] == sis_donor_ids).sum().item()) / float(sis_n)
        rul_kept = int(ret_ok[sis_n : sis_n + rul_n].sum().item())
        rul_prior = max(int(keep_ret[sis_n : sis_n + rul_n].sum().item()), 1)
        nonsis_kept = int(ret_ok[sis_n:].sum().item())
        nonsis_prior = max(int(keep_ret[sis_n:].sum().item()), 1)
        tot_kept = int(ret_ok.sum().item())
        tot_prior = max(int(keep_ret.sum().item()), 1)

        min_attr = min(h / float(n_forms) for h in t_hits)
        ret_frac = tot_kept / float(tot_prior)
        nonsis_frac = nonsis_kept / float(nonsis_prior)
        sis_frac = sis_kept / float(sis_prior)
        rul_frac = rul_kept / float(rul_prior)

        pass_strict = bool(min_attr >= 0.75 - 1e-12 and ret_frac >= 0.98 - 1e-12 and sis_frac >= 0.98 - 1e-12 and rul_frac >= 0.98 - 1e-12)
        pass_loose = bool(min_attr >= 0.75 - 1e-12 and nonsis_frac >= 0.98 - 1e-12 and rul_frac >= 0.98 - 1e-12)

        out_ev = {
            "target_hits": t_hits,
            "forms": n_forms,
            "min_attr_acc": round(min_attr, 5),
            "mean_attr_acc": round(sum(t_hits) / float(n_t), 5),
            "retention_frac": round(ret_frac, 5),
            "non_sister_retention": round(nonsis_frac, 5),
            "sister_city_retention": round(sis_frac, 5),
            "sister_city_donor_bleed": round(sis_bleed, 5),
            "global_rule_retention": round(rul_frac, 5),
            "pass_strict_sister": pass_strict,
            "pass_loose_no_sister": pass_loose,
        }
        if compute_kl:
            logp_new = torch.log_softmax(logits[n_t:].float(), dim=-1)
            kl_per_row = (base_te_p_ret * (base_te_logp_ret - logp_new)).sum(dim=-1)
            out_ev["sister_kl_nats"] = round(float(kl_per_row[:sis_n].mean().item()), 5)
            out_ev["rule_kl_nats"] = round(float(kl_per_row[sis_n : sis_n + rul_n].mean().item()), 5)
            out_ev["unrelated_kl_nats"] = round(float(kl_per_row[sis_n + rul_n :].mean().item()), 5)
        return out_ev

    def make_dev_sorter(gate_key: str):
        pass_k = "pass_strict_sister" if gate_key == "strict" else "pass_loose_no_sister"

        def _sorter(cand: dict):
            ev = cand["dev"]
            gate_ret = min(ev["retention_frac"], ev["sister_city_retention"], ev["global_rule_retention"]) if gate_key == "strict" else min(ev["non_sister_retention"], ev["global_rule_retention"])
            if ev[pass_k]:
                return (1, ev["min_attr_acc"], ev["mean_attr_acc"], -cand["l2"], -cand["step"])
            return (0, int(gate_ret >= 0.98 - 1e-12), ev["min_attr_acc"], ev["mean_attr_acc"], -cand["l2"])

        return _sorter

    n_per_layer = base_down_fp32[0].shape[1]
    out_dim = base_down_fp32[0].shape[0]
    lr_col = float(wrapper.spec["lr_col"])

    regimes_out = {}
    for reg_name, reg_idx_arr, f_diag, k_pres in (
        ("reg_with_sister", reg_idx_with_sis, fisher_with_sis, keys_pres_with_sis),
        ("reg_without_sister", reg_idx_no_sis, fisher_no_sis, keys_pres_no_sis),
    ):
        f_tilde_r = f_diag + 0.01 * f_diag.mean() + 1e-18
        memit_qr = e24.precompute_memit_right_qr(keys_edit, k_pres, dev)
        alpha_qr = e24.precompute_alphaedit_right_qr(keys_edit, k_pres, dev)
        # Choose step/gain per K using the matching evaluation gate for clean 2x2 AND cross-grade EVERY K under BOTH gates!
        native_gate = "strict" if reg_name == "reg_with_sister" else "loose"
        sorter_native = make_dev_sorter(native_gate)

        eds_r = {ed: {"edits": {}, "ranks_strict": {}, "ranks_loose": {}, "dev_selected_strict": {}, "dev_selected_loose": {}} for ed in ("fisher_col", "memit_kv", "alphaedit_kv")}

        for arm_name in ("S_coh", "S_mix"):
            t_tr12, t_dv12, t_te18, t_sis24 = arm_target_ids[arm_name]
            pkg_words = tuple(w.lower() for w in tr[arm_name])

            # 1) Fisher column editor (exact 12 target + 52 background prompts in BOTH reg modes!)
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
            order = np.argsort(-(g_col / torch.sqrt(f_tilde_r)).cpu().numpy(), kind="stable")

            ed_idx = torch.as_tensor(np.r_[np.arange(12), reg_idx_arr], dtype=torch.long, device=dev)
            ed_targets = torch.cat([t_tr12, base_tr_preds[torch.as_tensor(reg_idx_arr, device=dev)]], dim=0)
            ed_weights = torch.empty(len(ed_idx), device=dev)
            ed_weights[:12] = 0.55 / 12.0
            ed_weights[12:] = 0.45 / 52.0

            f_cands = []
            for b_k in e24.BUDGETS:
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
                    for step in range(1, max(e24.EDIT_STEPS) + 1):
                        opt.zero_grad(set_to_none=True)
                        lg_e = wrapper.forward_last_logits(enc_tr, ed_idx, batch_size=64).float()
                        (F.cross_entropy(lg_e, ed_targets, reduction="none") * ed_weights).sum().backward()
                        opt.step()
                        if step in e24.EDIT_STEPS:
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
                                dv_lg = wrapper.forward_last_logits(enc_dv)
                                dv_ev = score_split_both_gates(dv_lg, base_dv_preds, keep_dv, t_dv12, t_sis24, 4, compute_kl=False)
                                f_cands.append({"budget_k": int(b_k), "step": int(step), "l2": round(float(math.sqrt(l2_sq)), 6), "dev": dv_ev, "_snaps": snaps})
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

            best_f_by_k = [max((c for c in f_cands if c["budget_k"] == k), key=sorter_native) for k in e24.BUDGETS]
            f_list = []
            for c in best_f_by_k:
                snaps = c.pop("_snaps")
                with torch.no_grad():
                    for l_o, bw in enumerate(base_down_fp32):
                        down_params[l_o].copy_(bw.to(torch.bfloat16))
                    for l_o, ct, upd in snaps:
                        down_params[l_o][:, ct] = upd
                    te_lg = wrapper.forward_last_logits(enc_te)
                    c["test"] = score_split_both_gates(te_lg, base_te_preds, keep_te, t_te18, t_sis24, 6, compute_kl=True)
                    if c["budget_k"] == 8 or c["dev"]["pass_strict_sister"] or c["dev"]["pass_loose_no_sister"]:
                        fg_words = wrapper.greedy_first_words(te_t_prompts)
                        c["test"]["free_gen_exact_word_acc"] = round(
                            sum(1 for a in range(3) for t_i in range(6) if fg_words[6 * a + t_i] == pkg_words[a]) / 18.0, 5
                        )
                    f_list.append(c)
            for c in f_cands:
                c.pop("_snaps", None)
            with torch.no_grad():
                for l_o, bw in enumerate(base_down_fp32):
                    down_params[l_o].copy_(bw.to(torch.bfloat16))

            eds_r["fisher_col"]["edits"][arm_name] = f_list
            eds_r["fisher_col"]["ranks_strict"][arm_name] = next((i for i, r in enumerate(f_list) if r["test"]["pass_strict_sister"]), 6)
            eds_r["fisher_col"]["ranks_loose"][arm_name] = next((i for i, r in enumerate(f_list) if r["test"]["pass_loose_no_sister"]), 6)
            for gk, pk in (("strict", "pass_strict_sister"), ("loose", "pass_loose_no_sister")):
                pick = next((r for r in f_list if r["dev"][pk]), None)
                eds_r["fisher_col"][f"dev_selected_{gk}"][arm_name] = {
                    "dev_passed": pick is not None,
                    "selected_k": pick["budget_k"] if pick is not None else None,
                    "test_pass_strict": bool(pick["test"]["pass_strict_sister"]) if pick is not None else False,
                    "test_pass_loose": bool(pick["test"]["pass_loose_no_sister"]) if pick is not None else False,
                    "free_gen_exact_word_acc": float(pick["test"].get("free_gen_exact_word_acc", 0.0)) if pick is not None else 0.0,
                }

            # 2) & 3) MEMIT and AlphaEdit
            for ed_key, qr_factors in (("memit_kv", memit_qr), ("alphaedit_kv", alpha_qr)):
                factors = e24.compute_kv_layer_factors_from_qr(qr_factors, arm_kv_deltas[arm_name])
                comp_pool = [(float(sv), l_o, r_i) for l_o, (_u, s_vec, _vt) in enumerate(factors) for r_i, sv in enumerate(s_vec) if sv > 1e-12]
                comp_pool.sort(key=lambda t: (-t[0], t[1], t[2]))

                kv_cands = []
                for b_k in e24.BUDGETS:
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
                    for g_i, alpha in enumerate(e24.KV_GAINS, 1):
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
                            dv_lg = wrapper.forward_last_logits(enc_dv)
                            dv_ev = score_split_both_gates(dv_lg, base_dv_preds, keep_dv, t_dv12, t_sis24, 4, compute_kl=False)
                            kv_cands.append({"budget_k": int(b_k), "step": g_i, "alpha": float(alpha), "l2": round(float(math.sqrt(l2_sq)), 6), "dev": dv_ev, "_snap": snap_f})
                            for l_o, bw in enumerate(base_down_fp32):
                                down_params[l_o].copy_(bw.to(torch.bfloat16))

                best_kv_by_k = [max((c for c in kv_cands if c["budget_k"] == k), key=sorter_native) for k in e24.BUDGETS]
                kv_list = []
                for c in best_kv_by_k:
                    sn = c.pop("_snap")
                    with torch.no_grad():
                        for l_o, bw in enumerate(base_down_fp32):
                            down_params[l_o].copy_(sn[l_o] if l_o in sn else bw.to(torch.bfloat16))
                        te_lg = wrapper.forward_last_logits(enc_te)
                        c["test"] = score_split_both_gates(te_lg, base_te_preds, keep_te, t_te18, t_sis24, 6, compute_kl=True)
                        if c["budget_k"] == 8 or c["dev"]["pass_strict_sister"] or c["dev"]["pass_loose_no_sister"]:
                            fg_w = wrapper.greedy_first_words(te_t_prompts)
                            c["test"]["free_gen_exact_word_acc"] = round(
                                sum(1 for a in range(3) for t_i in range(6) if fg_w[6 * a + t_i] == pkg_words[a]) / 18.0, 5
                            )
                        kv_list.append(c)
                for c in kv_cands:
                    c.pop("_snap", None)
                with torch.no_grad():
                    for l_o, bw in enumerate(base_down_fp32):
                        down_params[l_o].copy_(bw.to(torch.bfloat16))

                eds_r[ed_key]["edits"][arm_name] = kv_list
                eds_r[ed_key]["ranks_strict"][arm_name] = next((i for i, r in enumerate(kv_list) if r["test"]["pass_strict_sister"]), 6)
                eds_r[ed_key]["ranks_loose"][arm_name] = next((i for i, r in enumerate(kv_list) if r["test"]["pass_loose_no_sister"]), 6)
                for gk, pk in (("strict", "pass_strict_sister"), ("loose", "pass_loose_no_sister")):
                    pick = next((r for r in kv_list if r["dev"][pk]), None)
                    eds_r[ed_key][f"dev_selected_{gk}"][arm_name] = {
                        "dev_passed": pick is not None,
                        "selected_k": pick["budget_k"] if pick is not None else None,
                        "test_pass_strict": bool(pick["test"]["pass_strict_sister"]) if pick is not None else False,
                        "test_pass_loose": bool(pick["test"]["pass_loose_no_sister"]) if pick is not None else False,
                        "free_gen_exact_word_acc": float(pick["test"].get("free_gen_exact_word_acc", 0.0)) if pick is not None else 0.0,
                    }

        regimes_out[reg_name] = eds_r

    return {
        "trial_id": tr["trial_id"],
        "city": city,
        "source_country": tr["source_country"],
        "old_answers": tr["old_answers"],
        "S_coh": tr["S_coh"],
        "S_mix": tr["S_mix"],
        "admit_eligible": admit_eligible,
        "admit_attr_base": adm_attr_base,
        "dev_attr_base": dv_attr_base,
        "test_attr_base": te_attr_base,
        "demo_city_collisions": 0,
        "regularization_prompt_budget": 52,
        "provenance": wrapper.provenance,
        "protocol_lock_sha256": lock_sha,
        "code_sha256": code_sha,
        "preedit": {
            "arms": arm_preedit,
            "pair_signs_coh_cheaper": {
                "C_unit": 1 if (arm_preedit["S_mix"]["C_unit"] - arm_preedit["S_coh"]["C_unit"]) > 1e-12 else (-1 if (arm_preedit["S_mix"]["C_unit"] - arm_preedit["S_coh"]["C_unit"]) < -1e-12 else 0),
                "C_phys": 1 if (arm_preedit["S_mix"]["C_phys"] - arm_preedit["S_coh"]["C_phys"]) > 1e-12 else (-1 if (arm_preedit["S_mix"]["C_phys"] - arm_preedit["S_coh"]["C_phys"]) < -1e-12 else 0),
                "QP_phys": 1 if (arm_preedit["S_mix"]["QP_phys"] - arm_preedit["S_coh"]["QP_phys"]) > 1e-12 else (-1 if (arm_preedit["S_mix"]["QP_phys"] - arm_preedit["S_coh"]["QP_phys"]) < -1e-12 else 0),
                "within_cos": 1 if (arm_preedit["S_coh"]["within_cos_mean"] - arm_preedit["S_mix"]["within_cos_mean"]) > 1e-12 else (-1 if (arm_preedit["S_coh"]["within_cos_mean"] - arm_preedit["S_mix"]["within_cos_mean"]) < -1e-12 else 0),
                "diagonal": 1 if (arm_preedit["S_mix"]["diagonal"] - arm_preedit["S_coh"]["diagonal"]) > 1e-12 else (-1 if (arm_preedit["S_mix"]["diagonal"] - arm_preedit["S_coh"]["diagonal"]) < -1e-12 else 0),
                "soker_intrinsic": 1 if (arm_preedit["S_coh"]["soker_intrinsic"] - arm_preedit["S_mix"]["soker_intrinsic"]) > 1e-12 else (-1 if (arm_preedit["S_coh"]["soker_intrinsic"] - arm_preedit["S_mix"]["soker_intrinsic"]) < -1e-12 else 0),
            },
            "within_cos_coh_minus_mix": float(arm_preedit["S_coh"]["within_cos_mean"] - arm_preedit["S_mix"]["within_cos_mean"]),
            "within_cos_lastpos_pex_coh_minus_mix": float(arm_preedit["S_coh"]["within_cos_mean_lastpos_pex"] - arm_preedit["S_mix"]["within_cos_mean_lastpos_pex"]),
            "within_cos_unwhitened_coh_minus_mix": float(arm_preedit["S_coh"]["within_cos_mean_unwhitened"] - arm_preedit["S_mix"]["within_cos_mean_unwhitened"]),
            "nonlexical_cos_coh_minus_mix": float(arm_preedit["S_coh"]["nonlexical_cos_mean"] - arm_preedit["S_mix"]["nonlexical_cos_mean"]),
            "pair_01_country_lang_gap": float(arm_preedit["S_coh"]["pair_01_country_lang_cos"] - arm_preedit["S_mix"]["pair_01_country_lang_cos"]),
        },
        "regimes": regimes_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=tuple(e24.MODEL_SPECS.keys()), required=True)
    ap.add_argument("--phase", choices=("dev", "main"), required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    assert_zero_prompt_collisions()
    lock_sha = e24.verify_protocol_lock(HERE)
    code_sha = e24.sha256_file(Path(__file__))
    e24.configure_determinism(strict=True)
    e24.verify_exclusive_gpus()
    device = torch.device("cuda:0")
    args.out.mkdir(parents=True, exist_ok=True)

    wrapper = e24.UnifiedCausalLMWrapper(args.model, device, check_words_ring=DONOR_RING)
    base_down_fp32 = [wrapper.down_module(l).weight.detach().float().clone() for l in wrapper.active_layers]
    rules_by_split = {sp: build_split_country_rules(sp) for sp in ("train", "dev", "test")}
    trials = build_city_trials(args.phase)

    if args.phase == "dev" and args.shard == 0:
        aa_path = args.out / f"e29_{args.model}_aa.json"
        if not aa_path.exists():
            h1 = e24.canonical_hash(evaluate_city_trial_e29(wrapper, base_down_fp32, trials, 0, rules_by_split, code_sha, lock_sha))
            h2 = e24.canonical_hash(evaluate_city_trial_e29(wrapper, base_down_fp32, trials, 0, rules_by_split, code_sha, lock_sha))
            assert h1 == h2, f"E29 A/A mismatch on {args.model}: {h1} != {h2}"
            e24.save_json(aa_path, {"passed": True, "model": args.model, "hashes": [h1, h2], "provenance": wrapper.provenance, "protocol_lock_sha256": lock_sha, "code_sha256": code_sha})
            e24.report_metric(**{f"e29_{args.model}_aa_passed": 1})
            print(f"[E29 A/A PASSED] {args.model} {h1}", flush=True)

    shard_indices = list(range(len(trials)))[args.shard :: args.num_shards]
    for idx in shard_indices:
        city_slug = trials[idx]["city"].lower()
        dst = args.out / f"e29_{args.model}_{args.phase}_{idx:02d}_{city_slug}.json"
        if dst.exists():
            continue
        t0 = time.monotonic()
        rec = evaluate_city_trial_e29(wrapper, base_down_fp32, trials, idx, rules_by_split, code_sha, lock_sha)
        dt = round(time.monotonic() - t0, 2)
        rec["seconds"] = dt
        rec["model_key"] = args.model
        e24.save_json(dst, rec)

        # Fixed K=8 (index 3) sister bleed comparison on AlphaEdit
        b_with = 0.5 * (
            rec["regimes"]["reg_with_sister"]["alphaedit_kv"]["edits"]["S_coh"][3]["test"]["sister_city_donor_bleed"]
            + rec["regimes"]["reg_with_sister"]["alphaedit_kv"]["edits"]["S_mix"][3]["test"]["sister_city_donor_bleed"]
        )
        b_no = 0.5 * (
            rec["regimes"]["reg_without_sister"]["alphaedit_kv"]["edits"]["S_coh"][3]["test"]["sister_city_donor_bleed"]
            + rec["regimes"]["reg_without_sister"]["alphaedit_kv"]["edits"]["S_mix"][3]["test"]["sister_city_donor_bleed"]
        )
        e24.report_metric(trial_id=idx, admit_eligible=int(rec["admit_eligible"]), k8_bleed_with=round(b_with, 4), k8_bleed_no=round(b_no, 4), seconds=dt)
        print(
            f"[E29 {args.model} {args.phase}] #{idx:02d} {rec['city']} admit={int(rec['admit_eligible'])} "
            f"K8_bleed(with={100*b_with:.1f}%, without={100*b_no:.1f}%) ({dt}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
