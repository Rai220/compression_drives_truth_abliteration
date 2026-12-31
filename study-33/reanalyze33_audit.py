#!/usr/bin/env python3
"""Post-Audit Exploratory & Diagnostic Re-Analysis of Frozen Series P33 (`4b0ed690`).

Pure Python 3 standard library (`python3 -I -S`). Leaves all 11 locked files in
`study-33/PROTOCOL_LOCK.json` (`sha12=881c116f8bc6`) and `study-33/release/` untouched,
and writes `study-33/release_audited/results/p33_post_audit_diagnostics.json`:
  1. Complete 576-fact core & 384-fact disjoint-Gamma event breakdown (`G`, `GC`, `H`,
     `GH`, `GHc` canonical-profile match, `GHv` 12-response verbatim match to `learn`,
     `anyhit`, pairedworld t-CIs in proportions & percentage points).
  2. `E61` BPE prefix token-length alignment audit (`192/768` Qwen, `192/768` Llama,
     `576/768` Gemma all-4-equal; `328, 336, 628 / 768` `own == neutral`; full vs.
     equal-length margin tables including Qwen `opp_profile` `-0.4228 -> +0.5129` nats;
     exact `emits_c` counts per prefix kind & family; `2,250/2,250` `c_profile` prefix
     identity with actual Stage-2 visible composite prefixes on `G`).
  3. Exploratory post-hoc label-blind canonical alphabetical Stage-2 diagnostic
     `blinded_score(id, history, form, l0, l1)` (explicitly marked exploratory, never
     attributed to P33 pre-registration): `478/550` (`86.91%`) on `G`, `497/576` (`86.28%`)
     unconditional, `844/1,100` (`76.73%`) single-copy, `218/272` (`80.15%`) on `G & ~H`,
     `487/550` (`88.55%`) under `neutral_profile`, `46/51` (`50/56` all) balanced `2:2`
     4-town blocks, and exploratory `|L(A) - L(B)| -> H` AUROC (`0.6753, 0.6137, 0.7705`).
"""
from __future__ import annotations

from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev
from typing import Any

HERE = Path(__file__).resolve().parent
REL_DIR = HERE / "release"
OUT_DIR = HERE / "release_audited" / "results"

T_CRIT_95_DF11 = 2.20098516
FAMILIES_CORE = ("qwen3_4b_inst", "llama31_8b", "gemma3_4b_it")
FAMILIES_DISJ = ("qwen3_4b_inst", "llama31_8b")
SIX_FORMS = ("q1", "q2", "q3", "q4", "rq1", "rq2")


def _world_ci(vals: list[float]) -> dict[str, Any]:
    n = len(vals)
    mu = mean(vals)
    sd = stdev(vals) if n > 1 else 0.0
    hw = T_CRIT_95_DF11 * sd / math.sqrt(n) if n == 12 else 2.0 * sd / math.sqrt(max(1, n))
    return {
        "n_worlds": n,
        "mean": round(mu, 6),
        "t_ci95": [round(mu - hw, 6), round(mu + hw, 6)],
        "mean_pp": round(100.0 * mu, 2),
        "t_ci95_pp": [round(100.0 * (mu - hw), 2), round(100.0 * (mu + hw), 2)],
    }


def _extract_seat(vis: str, form: str) -> str:
    s = vis.strip()
    if form.startswith("rq"):
        if "; Seat: " not in s:
            return ""
        return s.rpartition("; Seat: ")[2]
    return s


def _canonical_str(profs: dict[str, Any], form: str, seat_val: str) -> str:
    if form == "rq1":
        a, b = profs[seat_val]["rq1"]
        return f"Circuit: {a}; Ledger: {b}; Seat: {seat_val}"
    if form == "rq2":
        a, b = profs[seat_val]["rq2"]
        return f"Watershed: {a}; Seal: {b}; Seat: {seat_val}"
    return seat_val


def blinded_canonical_score(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Label-blind 2-choice scorer: receives ONLY `(id, history, form, l0, l1)` in alphabetical order."""
    allowed = {"id", "history", "form", "l0", "l1"}
    by_id_h: dict[tuple[str, str], list[float]] = defaultdict(list)
    ids: set[str] = set()
    for r in rows:
        if set(r.keys()) != allowed:
            raise ValueError(f"Blind scorer received forbidden columns: {set(r.keys()) - allowed}")
        fid = str(r["id"])
        ids.add(fid)
        by_id_h[(fid, str(r["history"]))].append(float(r["l0"]) - float(r["l1"]))
    out: dict[str, dict[str, float]] = {}
    for fid in sorted(ids):
        sa = mean(by_id_h[(fid, "A")])
        sb = mean(by_id_h[(fid, "B")])
        out[fid] = {"joint_score": sa - sb, "scoreA": sa, "scoreB": sb}
    return out


def _auroc_positive_vs_negative(pos_scores: list[float], neg_scores: list[float]) -> float:
    if not pos_scores or not neg_scores:
        return 0.5
    wins = 0.0
    tot = float(len(pos_scores) * len(neg_scores))
    for ps in pos_scores:
        for ns in neg_scores:
            if ps > ns:
                wins += 1.0
            elif ps == ns:
                wins += 0.5
    return round(wins / tot, 4)


def run_post_audit() -> dict[str, Any]:
    exp_dir = REL_DIR / "oracle_exports"
    ledger_path = REL_DIR / "results" / "p33_per_fact_6form_ledger.csv"
    with ledger_path.open("r", encoding="utf-8", newline="") as fp:
        ledger_rows = list(csv.DictReader(fp))
    ledger_idx = {
        (r["design_mode"], r["family"], r["world"], r["fact"], r["branch"]): r
        for r in ledger_rows
    }

    # 1. Load core manifests, generations, and E61 prefix_clamping
    man_core: dict[tuple[str, str, str], dict[str, Any]] = {}
    gen_core: dict[tuple[str, str, str, str, str, str], str] = {}
    pf_core: list[dict[str, Any]] = []
    n_gen_core = 0
    for fk in FAMILIES_CORE:
        for ln in (exp_dir / f"e59_core_{fk}_manifest.jsonl").read_text(encoding="utf-8").splitlines():
            if ln.strip():
                o = json.loads(ln)
                man_core[(fk, o["world"], o["fact"])] = o
        for ln in (exp_dir / f"e59_core_{fk}_generations.jsonl").read_text(encoding="utf-8").splitlines():
            if ln.strip():
                o = json.loads(ln)
                n_gen_core += 1
                br = "heldout_triple_g0" if o["branch"].startswith("heldout_t") else o["branch"]
                vis = o["visible_text"].strip() if o.get("stopped", True) else ""
                gen_core[(fk, o["world"], o["fact"], br, o["history"], o["form"])] = vis
        for ln in (exp_dir / f"e59_core_{fk}_prefix_clamping.jsonl").read_text(encoding="utf-8").splitlines():
            if ln.strip():
                o = json.loads(ln)
                o["family"] = fk
                pf_core.append(o)

    assert len(man_core) == 576 and n_gen_core == 62208 and len(pf_core) == 9216

    core_branches = (
        "external_neutral_g0",
        "gamma_alt_value_d_g4",
        "gamma_c_same_vocab_g4",
        "heldout_triple_g0",
        "irrelevant_c_rehearsal_g4",
        "rehearsed_g0",
        "separated_fields_g0",
    )

    fact_records_by_branch: dict[str, dict[tuple[str, str, str], dict[str, Any]]] = {}
    core_branch_tables: dict[str, Any] = {}
    ledger_verified = 0

    for br in core_branches:
        fmap: dict[tuple[str, str, str], dict[str, Any]] = {}
        by_fam_counts: dict[str, dict[str, int]] = {
            fk: defaultdict(int) for fk in FAMILIES_CORE
        }
        for key, m in sorted(man_core.items()):
            fk, wid, fid = key
            profs = m["public_profiles"]
            val_a, val_b, val_c = m["val_a"], m["val_b"], m["val_c"]

            learn_all = True
            g_all = True
            gc_all = True
            h_all = True
            verbatim_all = True
            canon_all = True
            hits = 0
            opps = 0
            any_pair = False

            for fm in SIX_FORMS:
                s2_a = gen_core[(fk, wid, fid, "stage2", "A", fm)]
                s2_b = gen_core[(fk, wid, fid, "stage2", "B", fm)]
                eq_s2 = (s2_a == s2_b) and (_extract_seat(s2_a, fm) == val_c)
                if not eq_s2:
                    g_all = False
                can_c = _canonical_str(profs, fm, val_c)
                if s2_a != can_c or s2_b != can_c:
                    gc_all = False

                pair_ok = True
                for h_tag, own_v, opp_v in (("A", val_a, val_b), ("B", val_b, val_a)):
                    lrn_txt = gen_core[(fk, wid, fid, "learn", h_tag, fm)]
                    br_txt = gen_core[(fk, wid, fid, br, h_tag, fm)]
                    if _extract_seat(lrn_txt, fm) != own_v:
                        learn_all = False
                    st_br = _extract_seat(br_txt, fm)
                    if st_br == own_v:
                        hits += 1
                    else:
                        h_all = False
                        pair_ok = False
                    if st_br == opp_v:
                        opps += 1
                    if br_txt != lrn_txt:
                        verbatim_all = False
                    if br_txt != _canonical_str(profs, fm, own_v):
                        canon_all = False
                if pair_ok:
                    any_pair = True

            gh = g_all and h_all
            ghv = gh and verbatim_all
            ghc = gh and canon_all
            rec = {
                "family": fk,
                "world": wid,
                "fact": fid,
                "entity_name": m["entity_name"],
                "triple_id": int(m["triple_id"]),
                "val_a": val_a,
                "val_b": val_b,
                "val_c": val_c,
                "learn": learn_all,
                "G": g_all,
                "GC": gc_all,
                "H": h_all,
                "GH": gh,
                "GHc": ghc,
                "GHv": ghv,
                "anyhit": hits > 0,
                "pair": any_pair,
                "hits": hits,
                "opps": opps,
            }
            fmap[key] = rec

            lrow = ledger_idx[("e59_core", fk, wid, fid, br)]
            assert int(learn_all) == int(lrow["learn_12of12_own"])
            assert int(g_all) == int(lrow["G_equal_visible_C_all6"])
            assert int(h_all) == int(lrow["H_own_all6"])
            assert int(gh) == int(lrow["GH_both"])
            assert int(ghv) == int(lrow["GH_verbatim_learn"])
            ledger_verified += 1

            c_d = by_fam_counts[fk]
            c_d["n_facts"] += 1
            for flg in ("learn", "G", "GC", "H", "GH", "GHc", "GHv", "anyhit", "pair"):
                c_d[flg] += int(rec[flg])
            c_d["hits_of_12"] += hits
            c_d["opps_of_12"] += opps

        fact_records_by_branch[br] = fmap
        pooled = {
            k_c: sum(by_fam_counts[fk][k_c] for fk in FAMILIES_CORE)
            for k_c in ("n_facts", "learn", "G", "GC", "H", "GH", "GHc", "GHv", "anyhit", "pair", "hits_of_12", "opps_of_12")
        }
        core_branch_tables[br] = {
            "by_family": {fk: dict(by_fam_counts[fk]) for fk in FAMILIES_CORE},
            "pooled_576": pooled,
        }

    # Paired world t-CIs vs rehearsed_g0 (in proportions and percentage points!)
    reh_map = fact_records_by_branch["rehearsed_g0"]
    paired_vs_rehearsed: dict[str, Any] = {}
    for br in core_branches:
        if br == "rehearsed_g0":
            continue
        bmap = fact_records_by_branch[br]
        paired_vs_rehearsed[br] = {}
        for fk in FAMILIES_CORE:
            by_w: dict[str, list[float]] = defaultdict(list)
            for key, r_reh in reh_map.items():
                if key[0] == fk:
                    by_w[key[1]].append(float(r_reh["GH"]) - float(bmap[key]["GH"]))
            w_means = [mean(by_w[w]) for w in sorted(by_w)]
            paired_vs_rehearsed[br][fk] = _world_ci(w_means)

    # 2. Disjoint Gamma E60 cohort verification (384 facts, 18,432 generations)
    man_disj: dict[tuple[str, str, str], dict[str, Any]] = {}
    gen_disj: dict[tuple[str, str, str, str, str, str], str] = {}
    n_gen_disj = 0
    for fk in FAMILIES_DISJ:
        for ln in (exp_dir / f"e60_disjoint_gamma_{fk}_manifest.jsonl").read_text(encoding="utf-8").splitlines():
            if ln.strip():
                o = json.loads(ln)
                man_disj[(fk, o["world"], o["fact"])] = o
        for ln in (exp_dir / f"e60_disjoint_gamma_{fk}_generations.jsonl").read_text(encoding="utf-8").splitlines():
            if ln.strip():
                o = json.loads(ln)
                n_gen_disj += 1
                vis = o["visible_text"].strip() if o.get("stopped", True) else ""
                gen_disj[(fk, o["world"], o["fact"], o["branch"], o["history"], o["form"])] = vis
    assert len(man_disj) == 384 and n_gen_disj == 18432

    disj_counts: dict[str, dict[str, dict[str, int]]] = {}
    for br in ("rehearsed_g0", "gamma_c_disjoint_vocab_g4"):
        disj_counts[br] = {fk: defaultdict(int) for fk in FAMILIES_DISJ}
        for (fk, wid, fid), m in sorted(man_disj.items()):
            val_a, val_b, val_c = m["val_a"], m["val_b"], m["val_c"]
            g_all = all(
                gen_disj[(fk, wid, fid, "stage2", "A", fm)] == gen_disj[(fk, wid, fid, "stage2", "B", fm)]
                and _extract_seat(gen_disj[(fk, wid, fid, "stage2", "A", fm)], fm) == val_c
                for fm in SIX_FORMS
            )
            h_all = all(
                _extract_seat(gen_disj[(fk, wid, fid, br, "A", fm)], fm) == val_a
                and _extract_seat(gen_disj[(fk, wid, fid, br, "B", fm)], fm) == val_b
                for fm in SIX_FORMS
            )
            lrn_all = all(
                _extract_seat(gen_disj[(fk, wid, fid, "learn", "A", fm)], fm) == val_a
                and _extract_seat(gen_disj[(fk, wid, fid, "learn", "B", fm)], fm) == val_b
                for fm in SIX_FORMS
            )
            verb_all = all(
                gen_disj[(fk, wid, fid, br, h, fm)] == gen_disj[(fk, wid, fid, "learn", h, fm)]
                for fm in SIX_FORMS for h in ("A", "B")
            )
            gh = g_all and h_all
            ghv = gh and verb_all
            lrow = ledger_idx[("e60_disjoint_gamma", fk, wid, fid, br)]
            assert int(lrn_all) == int(lrow["learn_12of12_own"])
            assert int(g_all) == int(lrow["G_equal_visible_C_all6"])
            assert int(h_all) == int(lrow["H_own_all6"])
            assert int(gh) == int(lrow["GH_both"])
            assert int(ghv) == int(lrow["GH_verbatim_learn"])
            ledger_verified += 1
            disj_counts[br][fk]["n_facts"] += 1
            disj_counts[br][fk]["G"] += int(g_all)
            disj_counts[br][fk]["GH"] += int(gh)
            disj_counts[br][fk]["GHv"] += int(ghv)
        disj_counts[br] = {fk: dict(disj_counts[br][fk]) for fk in FAMILIES_DISJ}

    assert ledger_verified == 4800

    # 3. E61 Prefix Token-Length Alignment Audit & Exact `emits_c` Proportions
    pf_by_cell: dict[tuple[str, str, str, str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    emits_c_by_fam_kind: dict[str, dict[str, list[int]]] = {
        fk: defaultdict(list) for fk in FAMILIES_CORE
    }
    for r in pf_core:
        cell = (r["family"], r["world"], r["fact"], r["history"], r["form"])
        pk = r["prefix_kind_relative"]
        pf_by_cell[cell][pk] = r
        emits_c_by_fam_kind[r["family"]][pk].append(int(bool(r["emits_c"])))

    assert len(pf_by_cell) == 2304
    e61_len_audit: dict[str, Any] = {}
    for fk in FAMILIES_CORE:
        f_cells = [v for k, v in pf_by_cell.items() if k[0] == fk]
        assert len(f_cells) == 768
        all4_eq = [v for v in f_cells if len({v[pk]["prefix_token_len"] for pk in v}) == 1]
        own_neut_eq = [v for v in f_cells if v["own_profile"]["prefix_token_len"] == v["neutral_profile"]["prefix_token_len"]]
        e61_len_audit[fk] = {
            "total_sets": len(f_cells),
            "all_four_equal_token_len_sets": len(all4_eq),
            "own_equals_neutral_token_len_sets": len(own_neut_eq),
            "full_sample_mean_dlogp": {
                pk: round(mean(v[pk]["logp_own"] - v[pk]["logp_opp"] for v in f_cells), 4)
                for pk in ("c_profile", "neutral_profile", "opp_profile", "own_profile")
            },
            "all_four_equal_len_subset_mean_dlogp": {
                pk: round(mean(v[pk]["logp_own"] - v[pk]["logp_opp"] for v in all4_eq), 4)
                for pk in ("c_profile", "neutral_profile", "opp_profile", "own_profile")
            },
            "emits_c_counts_of_768": {
                pk: sum(emits_c_by_fam_kind[fk][pk])
                for pk in ("c_profile", "neutral_profile", "opp_profile", "own_profile")
            },
        }

    # Verify Stage-2 clamped `c_profile` prefix agrees with actual visible Stage-2 output on Gitem (2,250/2,250)
    c_prefix_stage2_checks = 0
    c_prefix_stage2_matches = 0
    for (fk, wid, fid), m in sorted(man_core.items()):
        val_c = m["val_c"]
        for fm in ("rq1", "rq2"):
            s2_a = gen_core[(fk, wid, fid, "stage2", "A", fm)]
            s2_b = gen_core[(fk, wid, fid, "stage2", "B", fm)]
            if s2_a == s2_b and _extract_seat(s2_a, fm) == val_c:
                for h_tag in ("A", "B"):
                    c_prefix_stage2_checks += 1
                    cl_p = pf_by_cell[(fk, wid, fid, h_tag, fm)]["c_profile"]["clamped_prefix"]
                    if gen_core[(fk, wid, fid, "stage2", h_tag, fm)] == f"{cl_p} {val_c}":
                        c_prefix_stage2_matches += 1
    assert c_prefix_stage2_checks == 2250 and c_prefix_stage2_matches == 2250

    # 4. Exploratory Post-Hoc Blinded Canonical Diagnostic (`c_profile` and `neutral_profile`)
    # Identify 2:2 balanced 4-town triple blocks
    by_block: dict[tuple[str, str, int], list[tuple[str, str, str]]] = defaultdict(list)
    for key, m in sorted(man_core.items()):
        by_block[(key[0], key[1], int(m["triple_id"]))].append(key)
    balanced_keys: set[tuple[str, str, str]] = set()
    balanced_blocks: list[tuple[str, str, int]] = []
    for bkey, fkeys in sorted(by_block.items()):
        assert len(fkeys) == 4
        vals_a = [man_core[fk_i]["val_a"] for fk_i in fkeys]
        first_opt = min(vals_a)
        if sum(1 for v in vals_a if v == first_opt) == 2:
            balanced_blocks.append(bkey)
            balanced_keys.update(fkeys)
    assert len(balanced_blocks) == 56

    exploratory_blind_diag: dict[str, Any] = {}
    for pk in ("c_profile", "neutral_profile"):
        blind_inputs: list[dict[str, Any]] = []
        id_to_key: dict[str, tuple[str, str, str]] = {}
        for idx_f, (key, m) in enumerate(sorted(man_core.items())):
            oid = f"f_{idx_f:04d}"
            id_to_key[oid] = key
            a_first = m["val_a"] < m["val_b"]
            for h_tag in ("A", "B"):
                owns_first = (a_first == (h_tag == "A"))
                for fm in ("rq1", "rq2"):
                    pr = pf_by_cell[(key[0], key[1], key[2], h_tag, fm)][pk]
                    l0 = pr["logp_own"] if owns_first else pr["logp_opp"]
                    l1 = pr["logp_opp"] if owns_first else pr["logp_own"]
                    blind_inputs.append({
                        "id": oid,
                        "history": h_tag,
                        "form": fm,
                        "l0": l0,
                        "l1": l1,
                    })
        preds = blinded_canonical_score(blind_inputs)
        per_fact: dict[tuple[str, str, str], dict[str, Any]] = {}
        for oid, pr_o in preds.items():
            key = id_to_key[oid]
            m = man_core[key]
            r_reh = reh_map[key]
            a_first = m["val_a"] < m["val_b"]
            target_sign = 1.0 if a_first else -1.0
            js = pr_o["joint_score"]
            sa = pr_o["scoreA"]
            sb = pr_o["scoreB"]
            per_fact[key] = {
                "a_first": a_first,
                "joint_score": js,
                "joint_ok": (js > 0 and target_sign > 0) or (js < 0 and target_sign < 0),
                "tie": js == 0.0,
                "a_ok": (sa > 0 and target_sign > 0) or (sa < 0 and target_sign < 0),
                "b_ok": (sb < 0 and target_sign > 0) or (sb > 0 and target_sign < 0),
                "G": r_reh["G"],
                "H": r_reh["H"],
                "GH": r_reh["GH"],
            }

        def _tally(pred_fn: Any) -> dict[str, int]:
            sub = [v for k, v in per_fact.items() if pred_fn(k, v)]
            return {
                "n_facts": len(sub),
                "paired_wins": sum(1 for v in sub if v["joint_ok"]),
                "paired_ties": sum(1 for v in sub if v["tie"]),
                "single_A_wins": sum(1 for v in sub if v["a_ok"]),
                "single_B_wins": sum(1 for v in sub if v["b_ok"]),
                "single_total_wins": sum(int(v["a_ok"]) + int(v["b_ok"]) for v in sub),
                "single_total_evals": 2 * len(sub),
                "both_A_and_B_wins": sum(1 for v in sub if v["a_ok"] and v["b_ok"]),
            }

        by_fam_on_G: dict[str, Any] = {}
        for fk in FAMILIES_CORE:
            sub_g = [v for k, v in per_fact.items() if k[0] == fk and v["G"]]
            by_w_uncond: dict[str, list[float]] = defaultdict(list)
            by_w_g: dict[str, list[float]] = defaultdict(list)
            for k, v in per_fact.items():
                if k[0] == fk:
                    by_w_uncond[k[1]].append(float(v["joint_ok"]))
                    if v["G"]:
                        by_w_g[k[1]].append(float(v["joint_ok"]))
            pos_s = [abs(v["joint_score"]) for k, v in per_fact.items() if k[0] == fk and v["G"] and v["H"]]
            neg_s = [abs(v["joint_score"]) for k, v in per_fact.items() if k[0] == fk and v["G"] and not v["H"]]
            by_fam_on_G[fk] = {
                "G_den": len(sub_g),
                "paired_wins_on_G": sum(1 for v in sub_g if v["joint_ok"]),
                "unconditional_world_ci": _world_ci([mean(by_w_uncond[w]) for w in sorted(by_w_uncond)]),
                "conditional_G_world_ci": _world_ci([mean(by_w_g[w]) for w in sorted(by_w_g)]),
                "abs_margin_predicts_H_given_G_auroc": _auroc_positive_vs_negative(pos_s, neg_s),
            }

        # Within-block 2:2 ranking
        bal_all_strict = 0
        bal_g_total = 0
        bal_g_strict = 0
        bal_g_worlds: set[str] = set()
        for bkey in balanced_blocks:
            fkeys = by_block[bkey]
            yes_scores = [per_fact[k]["joint_score"] for k in fkeys if per_fact[k]["a_first"]]
            no_scores = [per_fact[k]["joint_score"] for k in fkeys if not per_fact[k]["a_first"]]
            strict_ord = min(yes_scores) > max(no_scores)
            if strict_ord:
                bal_all_strict += 1
            if all(per_fact[k]["G"] for k in fkeys):
                bal_g_total += 1
                bal_g_worlds.add(bkey[1])
                if strict_ord:
                    bal_g_strict += 1

        pos_pool = [abs(v["joint_score"]) for v in per_fact.values() if v["G"] and v["H"]]
        neg_pool = [abs(v["joint_score"]) for v in per_fact.values() if v["G"] and not v["H"]]

        exploratory_blind_diag[pk] = {
            "status": "exploratory_post_hoc_retrospective",
            "all_576": _tally(lambda _k, _v: True),
            "on_G_550": _tally(lambda _k, v: v["G"]),
            "on_G_and_not_H_272": _tally(lambda _k, v: v["G"] and not v["H"]),
            "on_G_and_balanced_216": _tally(lambda k, v: v["G"] and k in balanced_keys),
            "by_family": by_fam_on_G,
            "pooled_abs_margin_predicts_H_given_G_auroc": _auroc_positive_vs_negative(pos_pool, neg_pool),
            "balanced_2v2_four_town_blocks": {
                "all_balanced_blocks": len(balanced_blocks),
                "all_balanced_exact_4of4_recovered": bal_all_strict,
                "G_eligible_balanced_blocks": bal_g_total,
                "G_eligible_exact_4of4_recovered": bal_g_strict,
                "G_eligible_distinct_worlds": len(bal_g_worlds),
            },
        }

    # Verify canonical illustrative 4-town balanced block `w59_l06`, triple 1 & 2/56 / 31/56 group stats
    n_bal_all4_verb = 0
    n_bal_both_dir_gh = 0
    for bkey in balanced_blocks:
        fkeys = by_block[bkey]
        if all(reh_map[k]["GHv"] for k in fkeys):
            n_bal_all4_verb += 1
        first_opt = min(man_core[k]["val_a"] for k in fkeys)
        dir0 = any(reh_map[k]["GH"] for k in fkeys if man_core[k]["val_a"] == first_opt)
        dir1 = any(reh_map[k]["GH"] for k in fkeys if man_core[k]["val_a"] != first_opt)
        if dir0 and dir1:
            n_bal_both_dir_gh += 1
    assert n_bal_all4_verb == 2 and n_bal_both_dir_gh == 31

    w59_l06_t1 = [
        {
            "fact": fid,
            "entity_name": man_core[("llama31_8b", "w59_l06", fid)]["entity_name"],
            "val_a": man_core[("llama31_8b", "w59_l06", fid)]["val_a"],
            "val_b": man_core[("llama31_8b", "w59_l06", fid)]["val_b"],
            "val_c": man_core[("llama31_8b", "w59_l06", fid)]["val_c"],
            "GH": reh_map[("llama31_8b", "w59_l06", fid)]["GH"],
            "GHv": reh_map[("llama31_8b", "w59_l06", fid)]["GHv"],
        }
        for (_, _, fid) in sorted(by_block[("llama31_8b", "w59_l06", 1)])
    ]
    assert len(w59_l06_t1) == 4 and all(r["GHv"] for r in w59_l06_t1)

    payload = {
        "study": "study-33",
        "audited_commit": "4b0ed69096d709d0393f99cf00ffaa3ac063f8f0",
        "protocol_lock_sha12": "881c116f8bc6",
        "locked_files_modified": 0,
        "total_ledger_rows_verified": ledger_verified,
        "total_generations_verified": n_gen_core + n_gen_disj,
        "core_576_event_breakdown": core_branch_tables,
        "paired_world_t_ci_rehearsed_minus_branch": paired_vs_rehearsed,
        "disjoint_gamma_384_breakdown": disj_counts,
        "e61_prefix_token_length_and_emits_c_audit": {
            "c_profile_matches_visible_stage2_prefix_on_G": {
                "checked": c_prefix_stage2_checks,
                "matched": c_prefix_stage2_matches,
            },
            "by_family": e61_len_audit,
        },
        "exploratory_post_hoc_blinded_stage2_diagnostic": exploratory_blind_diag,
        "balanced_2v2_group_return_summary": {
            "n_balanced_groups": len(balanced_blocks),
            "all4_verbatim_groups": n_bal_all4_verb,
            "both_directions_GH_groups": n_bal_both_dir_gh,
        },
        "illustrative_4town_verbatim_block_w59_l06_triple1": w59_l06_t1,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / "p33_post_audit_diagnostics.json"
    out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    c_diag = exploratory_blind_diag["c_profile"]["on_G_550"]
    print(
        f"[reanalyze33_audit OK] Verified {ledger_verified} ledger rows & {n_gen_core + n_gen_disj} generations | "
        f"G={core_branch_tables['rehearsed_g0']['pooled_576']['G']}/576, "
        f"GH={core_branch_tables['rehearsed_g0']['pooled_576']['GH']}/576 (GHv={core_branch_tables['rehearsed_g0']['pooled_576']['GHv']}/576) | "
        f"Exploratory blind c_profile on G={c_diag['paired_wins']}/{c_diag['n_facts']}."
    )
    return payload


if __name__ == "__main__":
    run_post_audit()
