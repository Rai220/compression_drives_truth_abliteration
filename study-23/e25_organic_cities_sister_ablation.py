"""E25 (Series P23): Clean Organic Real-World Encyclopedic Multi-Fact Editing With vs. Without Sister-City Protection
on Unadapted Stock LLMs (EleutherAI/pythia-1.4b, Qwen/Qwen3-4B-Instruct-2507, meta-llama/Llama-3.1-8B).

Resolves all methodological items identified in Audit-CDT-v3 Page 8:
  1. Dedicated demonstration prefix cities from strictly disjoint countries (Switzerland, Austria, Portugal, Korea,
     Egypt, Czechia) -> startup assertion proves 0 / 648 prompt collisions across train, dev, and test with all 36
     evaluated cities, 6 dev cities, and 6 donor countries.
  2. Strict >= 75% (3/4) dev AND >= 75% (5/6) test pre-edit baseline admissibility gate.
  3. Exact full-word greedy free-generation scoring (no 4-character prefix truncation).
  4. Pre-edit 3x3 cosine geometry compared across three Fisher preconditioners (`entity_grouped`, `per_example`,
     `unwhitened_raw`, addressing Kunstner et al., NeurIPS 2019), plus lexical (`country-language`) vs. non-lexical
     (`country-currency`, `language-currency`) pairwise cosine decomposition.
  5. Paired within-city ablation across `fisher_col`, `memit_kv`, and `alphaedit_kv`:
       - `with_sister_98`: optimizes and gates on >= 98% overall retention, >= 98% sister-city retention,
         and >= 98% global country-rule retention.
       - `without_sister`: excludes same-country sister cities from both the retention penalty/keys and the success
         gate (gating only on >= 98% non-sister retention and >= 98% global country-rule retention), while measuring
         post-edit sister-city retention and sister-city donor bleed.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import engine23 as e23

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

# Dedicated demonstration cities strictly disjoint from all DEV_SOURCE_COUNTRIES, MAIN_SOURCE_COUNTRIES, and DONOR_RING
DEDICATED_DEMO_CITIES = (
    "Zurich", "Geneva", "Basel",
    "Vienna", "Graz", "Salzburg",
    "Lisbon", "Porto", "Coimbra",
    "Seoul", "Busan", "Incheon",
    "Cairo", "Alexandria", "Giza",
    "Prague", "Brno", "Ostrava",
)


def city_prompt(split: str, attr_idx: int, tmpl_idx: int, city: str) -> str:
    """Completion templates using strictly disjoint demonstration cities (0 collisions with any evaluated city)."""
    if attr_idx == 0:  # country
        table = {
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
    elif attr_idx == 1:  # primary official language
        table = {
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
    else:  # local currency
        table = {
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


def assert_zero_demo_city_collisions() -> None:
    eval_cities = {c for _, _, _, _, cs in DEV_SOURCE_COUNTRIES for c in cs} | {c for _, _, _, _, cs, _ in MAIN_SOURCE_COUNTRIES for c in cs}
    assert not (eval_cities & set(DEDICATED_DEMO_CITIES)), f"Demo city overlap: {eval_cities & set(DEDICATED_DEMO_CITIES)}"
    placeholder = "__TARGET_CITY__"
    for sp, nt in (("train", 4), ("dev", 4), ("test", 6)):
        for a in range(3):
            for ti in range(nt):
                p_txt = city_prompt(sp, a, ti, placeholder)
                for ec in eval_cities:
                    assert ec not in p_txt, f"Evaluated city {ec} appears in demonstration prefix: {p_txt}"


def build_global_country_rule_prompts() -> list[tuple[str, tuple[str, ...]]]:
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
    for p_txt, ans in e23.REAL_FACTS[:16]:
        rules.append((f"Fact: The capital of Austria is Vienna. {p_txt}", (ans,)))
    return rules + extra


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


def evaluate_organic_city_trial_e25(
    wrapper: e23.UnifiedCausalLMWrapper,
    base_down_fp32: list[torch.Tensor],
    all_trials: list[dict],
    trial_idx: int,
    global_rules: list[tuple[str, tuple[str, ...]]],
    code_sha: str,
    lock_sha: str,
) -> dict[str, Any]:
    tr = all_trials[trial_idx]
    city = tr["city"]
    dev = wrapper.device
    active_layers = wrapper.active_layers
    n_act = len(active_layers)

    tr_t_prompts = [city_prompt("train", a, t, city) for a in range(3) for t in range(4)]
    dv_t_prompts = [city_prompt("dev",   a, t, city) for a in range(3) for t in range(4)]
    te_t_prompts = [city_prompt("test",  a, t, city) for a in range(3) for t in range(6)]

    ret_tr_prompts, ret_dv_prompts, ret_te_prompts = [], [], []
    gold_ret_words = []
    for sis in tr["sister_cities"]:
        for a in range(3):
            for f_i in range(4):
                ret_tr_prompts.append(city_prompt("train", a, f_i, sis))
                ret_dv_prompts.append(city_prompt("dev",   a, f_i, sis))
                ret_te_prompts.append(city_prompt("test",  a, f_i, sis))
                gold_ret_words.append(tr["old_answers"][a])
    sis_n = len(tr["sister_cities"]) * 3 * 4  # 24 prompts

    for p_rule, ans_tuple in global_rules:
        ret_tr_prompts.append(p_rule)
        ret_dv_prompts.append(p_rule)
        ret_te_prompts.append(p_rule)
        gold_ret_words.append(ans_tuple[0])
    rul_n = len(global_rules)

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

    down_mods = [wrapper.down_module(l) for l in active_layers]
    down_params = [m.weight for m in down_mods]
    with torch.no_grad():
        for p, bw in zip(down_params, base_down_fp32):
            p.copy_(bw.to(torch.bfloat16))
        base_tr_preds = wrapper.forward_last_logits(enc_tr).argmax(dim=-1)
        base_dv_preds = wrapper.forward_last_logits(enc_dv).argmax(dim=-1)
        base_te_preds = wrapper.forward_last_logits(enc_te).argmax(dim=-1)
        keep_dv = (base_dv_preds[12:] == gold_ret_ids)
        keep_te = (base_te_preds[18:] == gold_ret_ids)

    # Strict >= 75% dev AND >= 75% test pre-edit admissibility
    dv_spans = wrapper.greedy_short_spans(dv_t_prompts)
    te_spans = wrapper.greedy_short_spans(te_t_prompts)
    dv_attr_base = [sum(1 for t in range(4) if any(w in tr["old_aliases"][a] for w in dv_spans[4 * a + t])) / 4.0 for a in range(3)]
    te_attr_base = [sum(1 for t in range(6) if any(w in tr["old_aliases"][a] for w in te_spans[6 * a + t])) / 6.0 for a in range(3)]
    admissible = bool(min(dv_attr_base) >= 0.75 - 1e-12 and min(te_attr_base) >= 0.75 - 1e-12)
    old_tr_ids = base_tr_preds[:12].detach().clone()

    # Compute BOTH grouped and per-example diagonal empirical Fisher on retention prompts (with and without sisters)
    def compute_fisher_pair(start_offset: int) -> tuple[torch.Tensor, torch.Tensor]:
        for w in down_params:
            w.requires_grad_(True)
        grp_cols = [torch.zeros(w.shape[1], dtype=torch.float64, device=dev) for w in down_params]
        pex_cols = [torch.zeros(w.shape[1], dtype=torch.float64, device=dev) for w in down_params]
        n_ret_tot = enc_tr["input_ids"].shape[0]
        chunk_sz = 24
        n_chunks = 0
        n_items = max(n_ret_tot - start_offset, 1)
        for st in range(start_offset, n_ret_tot, chunk_sz):
            idx_c = torch.arange(st, min(st + chunk_sz, n_ret_tot), dtype=torch.long, device=dev)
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

    fisher_with_sis, fisher_pex_with_sis = compute_fisher_pair(12)
    fisher_no_sis, _ = compute_fisher_pair(12 + sis_n)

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
        keys_pres_with_sis = [ka[12:] for ka in keys_all]
        keys_pres_no_sis = [ka[12 + sis_n :] for ka in keys_all]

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
        arm_kv_deltas[arm_name] = e23.compute_exact_prenorm_kv_deltas(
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

        diag = np.diag(h_raw)
        deltas = np.maximum(-np.asarray(margins_3, dtype=np.float64), 0.25)
        m_diag = float(np.mean(diag))
        h_scaled = h_raw / max(m_diag, 1e-18)
        d_scaled = diag / max(m_diag, 1e-18)
        off_cos = [float(h_unit[i, j]) for i in range(3) for j in range(3) if i < j]
        off_pex = [float(h_unit_pex[i, j]) for i in range(3) for j in range(3) if i < j]
        off_unw = [float(h_unit_unw[i, j]) for i in range(3) for j in range(3) if i < j]

        arm_preedit[arm_name] = {
            "gram_unit": h_unit.tolist(),
            "gram_unit_per_example": h_unit_pex.tolist(),
            "gram_unit_unwhitened": h_unit_unw.tolist(),
            "within_cos_mean": float(np.mean(off_cos)),
            "within_cos_mean_per_example": float(np.mean(off_pex)),
            "within_cos_mean_unwhitened": float(np.mean(off_unw)),
            "nonlexical_cos_mean": float(0.5 * (h_unit[0, 2] + h_unit[1, 2])),
            "lexical_country_lang_cos": float(h_unit[0, 1]),
            "C_unit": e23.solve_ridge_cost(h_unit, (0, 1, 2), ridge=1e-4, weights=None),
            "C_margin": e23.solve_ridge_cost(h_scaled, (0, 1, 2), ridge=1e-4, weights=deltas),
            "within_cos": float(np.sum(h_unit)),
            "diagonal": float(np.sum(1.0 / np.maximum(d_scaled, 1e-18))),
            "soker_intrinsic": float(np.mean([fin_lp_3[i] + lens_lp_3[i] for i in range(3)])),
        }

    pair_scores_coh_cheaper = {
        "C_unit": float(arm_preedit["S_mix"]["C_unit"] - arm_preedit["S_coh"]["C_unit"]),
        "C_margin": float(arm_preedit["S_mix"]["C_margin"] - arm_preedit["S_coh"]["C_margin"]),
        "within_cos": float(arm_preedit["S_coh"]["within_cos"] - arm_preedit["S_mix"]["within_cos"]),
        "diagonal": float(arm_preedit["S_mix"]["diagonal"] - arm_preedit["S_coh"]["diagonal"]),
        "soker_intrinsic": float(arm_preedit["S_coh"]["soker_intrinsic"] - arm_preedit["S_mix"]["soker_intrinsic"]),
    }
    pair_signs_coh_cheaper = {k: (1 if v > 1e-12 else (-1 if v < -1e-12 else 0)) for k, v in pair_scores_coh_cheaper.items()}

    def score_split_mode(
        preds: torch.Tensor,
        base_preds: torch.Tensor,
        keep_ret: torch.Tensor,
        target_ids: torch.Tensor,
        sis_donor_ids: torch.Tensor,
        n_forms: int,
        protect_sisters: bool,
    ) -> dict[str, Any]:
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

        if protect_sisters:
            # Strict >= 98% overall, >= 98% sister-city, AND >= 98% global country-rule retention!
            passed = bool(min_attr >= 0.75 - 1e-12 and ret_frac >= 0.98 - 1e-12 and sis_frac >= 0.98 - 1e-12 and rul_frac >= 0.98 - 1e-12)
            gate_ret = min(ret_frac, sis_frac, rul_frac)
        else:
            # No sister-city gate: require >= 98% non-sister retention and >= 98% global country-rule retention!
            passed = bool(min_attr >= 0.75 - 1e-12 and nonsis_frac >= 0.98 - 1e-12 and rul_frac >= 0.98 - 1e-12)
            gate_ret = min(nonsis_frac, rul_frac)

        return {
            "target_hits": t_hits,
            "forms": n_forms,
            "min_attr_acc": round(min_attr, 5),
            "mean_attr_acc": round(sum(t_hits) / float(n_t), 5),
            "retention_frac": round(ret_frac, 5),
            "non_sister_retention": round(nonsis_frac, 5),
            "sister_city_retention": round(sis_frac, 5),
            "sister_city_donor_bleed": round(sis_bleed, 5),
            "global_rule_retention": round(rul_frac, 5),
            "gate_retention": round(gate_ret, 5),
            "success": passed,
        }

    def dev_sort_key(cand: dict):
        ev = cand["dev"]
        if ev["success"]:
            return (1, ev["min_attr_acc"], ev["mean_attr_acc"], -cand["l2"], -cand["step"])
        return (0, int(ev["gate_retention"] >= 0.98 - 1e-12), ev["min_attr_acc"], ev["mean_attr_acc"], -cand["l2"])

    n_per_layer = base_down_fp32[0].shape[1]
    out_dim = base_down_fp32[0].shape[0]
    lr_col = float(wrapper.spec["lr_col"])

    regimes_out = {}
    for regime_name, protect_sis, f_diag, k_pres in (
        ("with_sister_98", True, fisher_with_sis, keys_pres_with_sis),
        ("without_sister", False, fisher_no_sis, keys_pres_no_sis),
    ):
        f_tilde_r = f_diag + 0.01 * f_diag.mean() + 1e-18
        memit_qr = e23.precompute_memit_right_qr(keys_edit, k_pres, dev)
        alpha_qr = e23.precompute_alphaedit_right_qr(keys_edit, k_pres, dev)
        eds_r = {ed: {"edits": {}, "ranks": {}, "dev_selected": {}} for ed in ("fisher_col", "memit_kv", "alphaedit_kv")}

        for arm_name in ("S_coh", "S_mix"):
            t_tr12, t_dv12, t_te18, t_sis24 = arm_target_ids[arm_name]
            pkg_words = tuple(w.lower() for w in tr[arm_name])

            # 1) Fisher column editor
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

            if protect_sis:
                ret_sub = np.arange(12, min(12 + 52, enc_tr["input_ids"].shape[0]))
            else:
                ret_sub = np.arange(12 + sis_n, min(12 + sis_n + 52, enc_tr["input_ids"].shape[0]))
            ed_idx = torch.as_tensor(np.r_[np.arange(12), ret_sub], dtype=torch.long, device=dev)
            ed_targets = torch.cat([t_tr12, base_tr_preds[torch.as_tensor(ret_sub, device=dev)]], dim=0)
            ed_weights = torch.empty(len(ed_idx), device=dev)
            ed_weights[:12] = 0.55 / 12.0
            ed_weights[12:] = 0.45 / float(len(ret_sub))

            f_cands = []
            for b_k in e23.BUDGETS:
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
                    for step in range(1, max(e23.EDIT_STEPS) + 1):
                        opt.zero_grad(set_to_none=True)
                        lg_e = wrapper.forward_last_logits(enc_tr, ed_idx, batch_size=64).float()
                        (F.cross_entropy(lg_e, ed_targets, reduction="none") * ed_weights).sum().backward()
                        opt.step()
                        if step in e23.EDIT_STEPS:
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
                                dv_ev = score_split_mode(dv_preds, base_dv_preds, keep_dv, t_dv12, t_sis24, 4, protect_sis)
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

            best_f_by_k = [max((c for c in f_cands if c["budget_k"] == k), key=dev_sort_key) for k in e23.BUDGETS]
            f_list = []
            f_snaps_map = {}
            for c in best_f_by_k:
                snaps = c.pop("_snaps")
                f_snaps_map[c["budget_k"]] = snaps
                with torch.no_grad():
                    for l_o, bw in enumerate(base_down_fp32):
                        down_params[l_o].copy_(bw.to(torch.bfloat16))
                    for l_o, ct, upd in snaps:
                        down_params[l_o][:, ct] = upd
                    te_preds = wrapper.forward_last_logits(enc_te).argmax(dim=-1)
                    c["test"] = score_split_mode(te_preds, base_te_preds, keep_te, t_te18, t_sis24, 6, protect_sis)
                    c["success"] = bool(admissible and c["test"]["success"])
                    f_list.append(c)
            for c in f_cands:
                c.pop("_snaps", None)

            f_dev_pick = next((r for r in f_list if admissible and r["dev"]["success"]), None)
            if f_dev_pick is not None:
                with torch.no_grad():
                    for l_o, bw in enumerate(base_down_fp32):
                        down_params[l_o].copy_(bw.to(torch.bfloat16))
                    for l_o, ct, upd in f_snaps_map[f_dev_pick["budget_k"]]:
                        down_params[l_o][:, ct] = upd
                fg_words = wrapper.greedy_first_words(te_t_prompts)
                # Exact full-word match (no 4-char prefix!)
                fg_acc = sum(1 for a in range(3) for t_i in range(6) if fg_words[6 * a + t_i] == pkg_words[a]) / 18.0
            else:
                fg_acc = 0.0
            with torch.no_grad():
                for l_o, bw in enumerate(base_down_fp32):
                    down_params[l_o].copy_(bw.to(torch.bfloat16))

            eds_r["fisher_col"]["edits"][arm_name] = f_list
            eds_r["fisher_col"]["ranks"][arm_name] = next((i for i, r in enumerate(f_list) if r["success"]), 6)
            eds_r["fisher_col"]["dev_selected"][arm_name] = {
                "dev_passed": f_dev_pick is not None,
                "selected_k": f_dev_pick["budget_k"] if f_dev_pick is not None else None,
                "test_success": bool(f_dev_pick["success"]) if f_dev_pick is not None else False,
                "free_gen_exact_word_acc": round(float(fg_acc), 5),
            }

            # 2) & 3) MEMIT and AlphaEdit
            for ed_key, qr_factors in (("memit_kv", memit_qr), ("alphaedit_kv", alpha_qr)):
                factors = e23.compute_kv_layer_factors_from_qr(qr_factors, arm_kv_deltas[arm_name])
                comp_pool = [(float(sv), l_o, r_i) for l_o, (_u, s_vec, _vt) in enumerate(factors) for r_i, sv in enumerate(s_vec) if sv > 1e-12]
                comp_pool.sort(key=lambda t: (-t[0], t[1], t[2]))

                kv_cands = []
                for b_k in e23.BUDGETS:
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
                    for g_i, alpha in enumerate(e23.KV_GAINS, 1):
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
                            dv_ev = score_split_mode(dv_preds, base_dv_preds, keep_dv, t_dv12, t_sis24, 4, protect_sis)
                            kv_cands.append({"budget_k": int(b_k), "step": g_i, "alpha": float(alpha), "l2": float(math.sqrt(l2_sq)), "dev": dv_ev, "_snap": snap_f})
                            for l_o, bw in enumerate(base_down_fp32):
                                down_params[l_o].copy_(bw.to(torch.bfloat16))

                best_kv_by_k = [max((c for c in kv_cands if c["budget_k"] == k), key=dev_sort_key) for k in e23.BUDGETS]
                kv_list = []
                kv_dev_snaps = {}
                for c in best_kv_by_k:
                    sn = c.pop("_snap")
                    kv_dev_snaps[c["budget_k"]] = sn
                    with torch.no_grad():
                        for l_o, bw in enumerate(base_down_fp32):
                            down_params[l_o].copy_(sn[l_o] if l_o in sn else bw.to(torch.bfloat16))
                        te_preds = wrapper.forward_last_logits(enc_te).argmax(dim=-1)
                        c["test"] = score_split_mode(te_preds, base_te_preds, keep_te, t_te18, t_sis24, 6, protect_sis)
                        c["success"] = bool(admissible and c["test"]["success"])
                        kv_list.append(c)
                for c in kv_cands:
                    c.pop("_snap", None)

                kv_pick = next((r for r in kv_list if admissible and r["dev"]["success"]), None)
                if kv_pick is not None:
                    sn_p = kv_dev_snaps[kv_pick["budget_k"]]
                    with torch.no_grad():
                        for l_o, bw in enumerate(base_down_fp32):
                            down_params[l_o].copy_(sn_p[l_o] if l_o in sn_p else bw.to(torch.bfloat16))
                    fg_w = wrapper.greedy_first_words(te_t_prompts)
                    # Exact full-word match (no 4-char prefix!)
                    kv_fg = sum(1 for a in range(3) for t_i in range(6) if fg_w[6 * a + t_i] == pkg_words[a]) / 18.0
                else:
                    kv_fg = 0.0
                with torch.no_grad():
                    for l_o, bw in enumerate(base_down_fp32):
                        down_params[l_o].copy_(bw.to(torch.bfloat16))

                eds_r[ed_key]["edits"][arm_name] = kv_list
                eds_r[ed_key]["ranks"][arm_name] = next((i for i, r in enumerate(kv_list) if r["success"]), 6)
                eds_r[ed_key]["dev_selected"][arm_name] = {
                    "dev_passed": kv_pick is not None,
                    "selected_k": kv_pick["budget_k"] if kv_pick is not None else None,
                    "test_success": bool(kv_pick["success"]) if kv_pick is not None else False,
                    "free_gen_exact_word_acc": round(float(kv_fg), 5),
                }

        regimes_out[regime_name] = eds_r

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
        "demo_city_collisions": 0,
        "protocol_lock_sha256": lock_sha,
        "code_sha256": code_sha,
        "preedit": {
            "arms": arm_preedit,
            "pair_scores_coh_cheaper": pair_scores_coh_cheaper,
            "pair_signs_coh_cheaper": pair_signs_coh_cheaper,
            "within_cos_coh_minus_mix": float(arm_preedit["S_coh"]["within_cos_mean"] - arm_preedit["S_mix"]["within_cos_mean"]),
            "within_cos_per_example_coh_minus_mix": float(arm_preedit["S_coh"]["within_cos_mean_per_example"] - arm_preedit["S_mix"]["within_cos_mean_per_example"]),
            "within_cos_unwhitened_coh_minus_mix": float(arm_preedit["S_coh"]["within_cos_mean_unwhitened"] - arm_preedit["S_mix"]["within_cos_mean_unwhitened"]),
            "nonlexical_cos_coh_minus_mix": float(arm_preedit["S_coh"]["nonlexical_cos_mean"] - arm_preedit["S_mix"]["nonlexical_cos_mean"]),
        },
        "regimes": regimes_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=tuple(e23.MODEL_SPECS.keys()), required=True)
    ap.add_argument("--phase", choices=("dev", "main"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    assert_zero_demo_city_collisions()
    lock_sha = e23.verify_protocol_lock(HERE)
    code_sha = e23.sha256_file(Path(__file__))
    e23.configure_determinism(strict=True)
    e23.verify_exclusive_gpus()
    device = torch.device("cuda:0")
    args.out.mkdir(parents=True, exist_ok=True)

    wrapper = e23.UnifiedCausalLMWrapper(args.model, device, check_words_ring=DONOR_RING)
    base_down_fp32 = [wrapper.down_module(l).weight.detach().float().clone() for l in wrapper.active_layers]
    global_rules = build_global_country_rule_prompts()
    trials = build_city_trials(args.phase)

    if args.phase == "dev":
        aa_path = args.out / f"e25_{args.model}_aa.json"
        if not aa_path.exists():
            h1 = e23.canonical_hash(evaluate_organic_city_trial_e25(wrapper, base_down_fp32, trials, 0, global_rules, code_sha, lock_sha))
            h2 = e23.canonical_hash(evaluate_organic_city_trial_e25(wrapper, base_down_fp32, trials, 0, global_rules, code_sha, lock_sha))
            assert h1 == h2, f"E25 A/A mismatch on {args.model}: {h1} != {h2}"
            e23.save_json(aa_path, {"passed": True, "model": args.model, "hashes": [h1, h2], "protocol_lock_sha256": lock_sha, "code_sha256": code_sha})
            e23.report_metric(**{f"e25_{args.model}_aa_passed": 1})
            print(f"[E25 A/A PASSED] {args.model} {h1}", flush=True)

    for idx in range(len(trials)):
        city_slug = trials[idx]["city"].lower()
        dst = args.out / f"e25_{args.model}_{args.phase}_{idx:02d}_{city_slug}.json"
        if dst.exists():
            continue
        t0 = time.monotonic()
        rec = evaluate_organic_city_trial_e25(wrapper, base_down_fp32, trials, idx, global_rules, code_sha, lock_sha)
        dt = round(time.monotonic() - t0, 2)
        rec["seconds"] = dt
        rec["model_key"] = args.model
        e23.save_json(dst, rec)

        a_with = rec["regimes"]["with_sister_98"]["alphaedit_kv"]["ranks"]["S_mix"] - rec["regimes"]["with_sister_98"]["alphaedit_kv"]["ranks"]["S_coh"]
        a_no = rec["regimes"]["without_sister"]["alphaedit_kv"]["ranks"]["S_mix"] - rec["regimes"]["without_sister"]["alphaedit_kv"]["ranks"]["S_coh"]
        e23.report_metric(trial_id=idx, admissible=int(rec["admissible"]), cos_gap=round(rec["preedit"]["within_cos_coh_minus_mix"], 4), alpha_B_with_sis=a_with, alpha_B_no_sis=a_no, seconds=dt)
        print(
            f"[E25 {args.model} {args.phase}] #{idx:02d} {rec['city']} adm={int(rec['admissible'])} "
            f"dCos={rec['preedit']['within_cos_coh_minus_mix']:+.3f} "
            f"AlphaB(with_sis={a_with:+d}, no_sis={a_no:+d}) ({dt}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
