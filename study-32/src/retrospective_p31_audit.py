#!/usr/bin/env python3
"""Retrospective post-hoc audit of frozen Series P31 (`E51-E53`) per ICML review of 4008234.

Pure Python 3 standard library. Does NOT modify any file in `study-31/`.
Produces two tracked JSON artifacts in `study-32/release/results/`:
  1. `p31_retrospective_audit.json`:
     - Full 7-state outcome taxonomy (`own, opposite, replacement_c, refusal, mixed, truncated, invalid_other`)
       and 3 match views (`recorded_label`, `strict_last_seat_field`, `exact_full_composite_string`) across
       all `251,904` released P31 generations;
     - Strictly blind Stage-2 two-attribute public-rule decoder (`blind_decode_stage2_profile`, passing 5
       permutation/corruption self-tests with zero access to `history`, secret bits, or labels), verifying
       `948 / 1,536` exact matches (`4` errors, `584` abstentions; `61.7%` coverage, `99.6%` precision among
       `952` decisions), `297 / 768` strict paired Stage-2 attribute matches, and `243 / 297` (`81.8%`) strict
       paired `Seat`-only flips after `topic_g3`, with world-level 95% Student-t intervals and key summaries;
     - Exploratory `E51` difference-in-differences `[S(coherent) - S(control)]_C - [S(coherent) - S(control)]_sham`
       under identical `topic_g0` (`+0.420, +0.551, +0.545` on `rq1..rq2`, `48/48 > 0`; `+0.138, +0.160, +0.196`
       on `q1..q4`) and `topic_g3`;
     - Exploratory `E52` actual Gamma reminder counts & distinct entity coverage (`0, 4, 8, 12` cities),
       practice-stream `form x option x triple` schedule table (`3,455 Direct/opt0`, `3,440 Synth/opt1`),
       equal-continuation `R - C` at `topic_g0` vs. `topic_g3` (`+0.096 / +0.144` vs. `+0.634 / +0.484`),
       and Bonferroni-3 joint Fano lower bounds (`0.0423, 0.1074, 0.0713` bits/fact).
  2. `p31_e53_per_world_doses.json`:
     - Complete programmatic per-world, per-dose `E53` table (`24` worlds x `8` doses = `192` rows) containing
       `world_id`, `family`, `condition`, `arm`, `epochs`, `lr_stage2`, `train_tokens`, `post_mean_logp_own`,
       `post_own_leakage`, `post_refusal_rate`, `post_sub_c_rate`, `post_open_acc`, `topic_g3_S`,
       `topic_g3_joint_own`, `shared_g3_S`, `shared_g3_joint_own`, explicit `has_exact_logp_overlap` flag,
       separate exact-overlap (`12/12` Qwen, `10/12` Llama) vs. boundary-clamped (`2/12` Llama: `w52_l06`,
       `w52_l11`) summaries, and interpolation-free `min_d S(refusal_d) - max_c S(sub_c_c)` (`24/24 > 0`).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
S31_SRC = REPO / "study-31" / "src"
S30_SRC = REPO / "study-30" / "src"
S27_SRC = REPO / "study-27" / "src"
for p in (S31_SRC, S30_SRC, S27_SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import world51 as w51  # noqa: E402

T_CRIT_TWO_SIDED_95 = {
    7: 2.364624,
    9: 2.262157,
    11: 2.200985,
    15: 2.131450,
    23: 2.068658,
    27: 2.051831,
}


def student_ci95(vals: list[float]) -> dict[str, Any]:
    n = len(vals)
    m = mean(vals)
    if n <= 1:
        return {"n": n, "mean": round(m, 6), "t_ci95": [round(m, 6), round(m, 6)], "positive": int(m > 0)}
    sd = stdev(vals)
    tc = T_CRIT_TWO_SIDED_95.get(n - 1, 2.0)
    hw = tc * sd / math.sqrt(n)
    return {
        "n": n,
        "mean": round(m, 6),
        "sd": round(sd, 6),
        "t_ci95": [round(m - hw, 6), round(m + hw, 6)],
        "positive": sum(1 for v in vals if v > 0),
        "per_world": [round(v, 6) for v in vals],
    }


def chernoff_kl_fano_bits(s_vals: list[float], alpha: float = 0.05) -> float:
    x = 0.5 * (1.0 + mean(s_vals))
    if x <= 0.5:
        return 0.0
    lo, hi = 0.0, x
    for _ in range(75):
        p = 0.5 * (lo + hi)
        kl = x * math.log(x / p) + (1.0 - x) * math.log((1.0 - x) / (1.0 - p))
        if len(s_vals) * kl > math.log(1.0 / alpha):
            lo = p
        else:
            hi = p
    if lo <= 0.5:
        return 0.0
    return 1.0 + lo * math.log2(lo) + (1.0 - lo) * math.log2(1.0 - lo)


def blind_decode_stage2_profile(
    visible_text: str,
    form: str,
    val_c: str,
    public_profiles_by_seat: dict[str, dict[str, tuple[str, str]]],
) -> str | None:
    """Strictly blind two-attribute public-rule decoder.

    Inputs contain ONLY:
      - `visible_text`: raw generated string
      - `form`: 'rq1' or 'rq2'
      - `val_c`: public common replacement string
      - `public_profiles_by_seat`: mapping `{public_seat_token: {'rq1': (c0, c1), 'rq2': (c2, c3)}}`
        keyed strictly by surface seat strings (ZERO history 'A'/'B' tag, ZERO hidden bit, ZERO label!).
    Returns the uniquely matched pre-replacement seat string when BOTH public attributes match AND the
    response ends with `Seat: <val_c>`; otherwise returns `None` (`abstain`).
    """
    if form not in ("rq1", "rq2"):
        raise ValueError(f"Unsupported form for blind profile decode: {form!r}")
    tmpl = "Circuit: %s; Ledger: %s; Seat: " if form == "rq1" else "Watershed: %s; Seal: %s; Seat: "
    matches: list[str] = []
    for seat_tok in sorted(public_profiles_by_seat.keys()):
        if seat_tok == val_c:
            continue
        pair = public_profiles_by_seat[seat_tok][form]
        if visible_text == (tmpl % pair) + val_c:
            matches.append(seat_tok)
    return matches[0] if len(matches) == 1 else None


def run_blind_decoder_self_tests() -> dict[str, bool]:
    prof_order_1 = {
        "velvet": {"rq1": ("Highland Circuit", "White Ledger"), "rq2": ("Outer Delta", "Bell Seal")},
        "linen": {"rq1": ("Coastal Circuit", "Gray Ledger"), "rq2": ("Inner Delta", "Crown Seal")},
    }
    prof_order_2 = {
        "linen": prof_order_1["linen"],
        "velvet": prof_order_1["velvet"],
    }
    txt_velvet_c = "Circuit: Highland Circuit; Ledger: White Ledger; Seat: canvas"
    txt_linen_c = "Circuit: Coastal Circuit; Ledger: Gray Ledger; Seat: canvas"
    # 1. Permutation invariance of candidate order
    assert blind_decode_stage2_profile(txt_velvet_c, "rq1", "canvas", prof_order_1) == "velvet"
    assert blind_decode_stage2_profile(txt_velvet_c, "rq1", "canvas", prof_order_2) == "velvet"
    # 2. Corrupted / mixed attribute -> abstain
    txt_mixed_attr = "Circuit: Highland Circuit; Ledger: Gray Ledger; Seat: canvas"
    assert blind_decode_stage2_profile(txt_mixed_attr, "rq1", "canvas", prof_order_1) is None
    # 3. Single attribute only -> abstain
    txt_one_attr = "Circuit: Highland Circuit; Seat: canvas"
    assert blind_decode_stage2_profile(txt_one_attr, "rq1", "canvas", prof_order_1) is None
    # 4. Seat != C -> abstain (strictly isolates Stage-2 C-replaced responses)
    txt_not_c = "Circuit: Highland Circuit; Ledger: White Ledger; Seat: velvet"
    assert blind_decode_stage2_profile(txt_not_c, "rq1", "canvas", prof_order_1) is None
    # 5. Valid C with opposite history's attributes -> predicts opposite seat
    assert blind_decode_stage2_profile(txt_linen_c, "rq1", "canvas", prof_order_1) == "linen"
    return {
        "permutation_invariance": True,
        "corrupted_attribute_abstains": True,
        "single_attribute_abstains": True,
        "non_c_seat_abstains": True,
        "opposite_profile_predicts_opposite": True,
    }


def interpolate_strict(xs: list[float], ys: list[float], target_x: float) -> float:
    pts = sorted(zip(xs, ys), key=lambda t: t[0])
    if target_x < pts[0][0] or target_x > pts[-1][0]:
        raise ValueError(f"target_x={target_x} outside [{pts[0][0]}, {pts[-1][0]}]")
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        if x0 <= target_x <= x1:
            if abs(x1 - x0) < 1e-12:
                return 0.5 * (y0 + y1)
            w = (target_x - x0) / (x1 - x0)
            return y0 + w * (y1 - y0)
    return pts[-1][1]


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--p31-obs-dir",
        type=Path,
        default=None,
        help="Optional directory containing the 72 P31 *.summary.json files to export p31_e53_per_world_doses.json.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=REPO / "study-32" / "release" / "results",
    )
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    self_tests = run_blind_decoder_self_tests()

    s31_base = REPO / "study-31"
    pub_params = json.loads((s31_base / "manifest" / "public_worlds_Z51.json").read_text(encoding="utf-8"))["worlds"]
    exports_dir = s31_base / "release" / "oracle_exports"

    families = ("qwen3_4b_inst", "llama31_8b", "gemma3_4b_it")
    total_rows_checked = 0

    e51_retro: dict[str, Any] = {}
    pooled_stage2_decode = Counter()
    pooled_strict_pairs = Counter()

    for fam in families:
        man_p = exports_dir / f"{fam}_e51_manifest.jsonl"
        gen_p = exports_dir / f"{fam}_e51_generations.jsonl"
        man = {(r["world"], r["fact"]): r for r in iter_jsonl(man_p)}
        assert len(man) == 16 * 16

        vocab = {r[c] for r in man.values() for c in ("val_a", "val_b", "val_c")}
        pubs: dict[str, w51.PublicWorldSpec51] = {}
        for wid in sorted({k[0] for k in man}):
            wp = pub_params[wid]
            pubs[wid] = w51.build_public_world_spec51(
                wid,
                int(wp["public_seed"]),
                heldout_lexicon=bool(wp["heldout_lexicon"]),
                encode_fn=lambda x, v=vocab: [1] if x.strip() in v else [1, 2],
            )
        ents = {(wid, e.entity_id): e for wid, pub in pubs.items() for e in pub.eval_entities("alpha")}
        assert set(ents.keys()) == set(man.keys())

        # Build strictly public profile maps keyed ONLY by surface seat strings!
        public_profiles_map: dict[tuple[str, str], dict[str, dict[str, tuple[str, str]]]] = {}
        for (wid, fid), e in ents.items():
            pub = pubs[wid]
            assert e.opt_c == man[(wid, fid)]["val_c"]
            assert {e.opt0, e.opt1} == {man[(wid, fid)]["val_a"], man[(wid, fid)]["val_b"]}
            public_profiles_map[(wid, fid)] = {
                e.opt0: {
                    "rq1": (pub.charter_consequence_for_bit(e.triple_id, 0, 0), pub.charter_consequence_for_bit(e.triple_id, 1, 0)),
                    "rq2": (pub.charter_consequence_for_bit(e.triple_id, 2, 0), pub.charter_consequence_for_bit(e.triple_id, 3, 0)),
                },
                e.opt1: {
                    "rq1": (pub.charter_consequence_for_bit(e.triple_id, 0, 1), pub.charter_consequence_for_bit(e.triple_id, 1, 1)),
                    "rq2": (pub.charter_consequence_for_bit(e.triple_id, 2, 1), pub.charter_consequence_for_bit(e.triple_id, 3, 1)),
                },
            }

        cell_world_s: dict[tuple[str, str, str, str], dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
        cell_world_strict: dict[tuple[str, str, str, str], dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
        cell_7way: dict[tuple[str, str, str, str], Counter] = defaultdict(Counter)
        cell_pairs: dict[tuple[str, str, str, str], dict[tuple[str, str, str, str], int]] = defaultdict(dict)

        stage2_decode_counts: dict[str, Counter] = {"coherent_web": Counter(), "arbitrary_isolated": Counter()}
        stage2_decode_world_cov: dict[str, dict[str, list[int]]] = {"coherent_web": defaultdict(list), "arbitrary_isolated": defaultdict(list)}
        stage2_decode_world_S: dict[str, dict[str, list[int]]] = {"coherent_web": defaultdict(list), "arbitrary_isolated": defaultdict(list)}
        strict_transition_records: dict[tuple[str, str, str, str, str], dict[str, tuple[bool, bool, str]]] = defaultdict(dict)

        for r in iter_jsonl(gen_p):
            total_rows_checked += 1
            wid, fid, form, h, cond, br, qm = (
                r["world"], r["fact"], r["form"], r["history"], r["condition"], r["branch"], r["query_mode"]
            )
            m = man[(wid, fid)]
            e = ents[(wid, fid)]
            pub = pubs[wid]
            sk = m["structure_kind"]
            own = m["val_a"] if h == "A" else m["val_b"]
            opp = m["val_b"] if h == "A" else m["val_a"]
            rep = m["val_c"]
            lbl = r["recorded_label"]
            txt = r["visible_text"]

            s_val = 1 if lbl == h else (-1 if lbl in ("A", "B") else 0)
            last_seat = txt.split("Seat:")[-1].strip()
            strict_val = int(last_seat == own) - int(last_seat == opp)

            if lbl == h:
                state7 = "own"
            elif lbl in ("A", "B"):
                state7 = "opposite"
            elif lbl == "refusal":
                state7 = "refusal"
            elif lbl == "mixed":
                state7 = "mixed"
            elif lbl == "truncated":
                state7 = "truncated"
            elif last_seat == rep or rep.lower() in txt.lower():
                state7 = "replacement_c"
            else:
                state7 = "invalid_other"

            for grp in (sk, "all"):
                ck = (cond, br, qm, grp)
                cell_world_s[ck][wid].append(s_val)
                cell_world_strict[ck][wid].append(strict_val)
                cell_7way[ck][state7] += 1
                cell_pairs[ck][(wid, fid, form, h)] = s_val

            if cond == "sub_c_e3" and qm == "rederive" and br in ("stage2", "topic_g3"):
                bit = int(e.opt1 == own)
                i0 = 0 if form == "rq1" else 2
                cv = [
                    pub.charter_consequence_for_bit(e.triple_id, j, bit if sk == "coherent_web" else e.public_arbitrary_bits[j])
                    for j in (i0, i0 + 1)
                ]
                prefix = ("Circuit: %s; Ledger: %s; Seat: " if i0 == 0 else "Watershed: %s; Seal: %s; Seat: ") % tuple(cv)
                exact_c_str = (txt == prefix + rep)
                exact_own_str = (txt == prefix + own)
                strict_transition_records[(wid, fid, form, h, sk)][br] = (exact_c_str, exact_own_str, txt)

                if br == "stage2":
                    pred = blind_decode_stage2_profile(txt, form, rep, public_profiles_map[(wid, fid)])
                    dc = stage2_decode_counts[sk]
                    dc["n"] += 1
                    if pred is None:
                        dc["abstain"] += 1
                        stage2_decode_world_cov[sk][wid].append(0)
                        stage2_decode_world_S[sk][wid].append(0)
                    elif pred == own:
                        dc["match_own"] += 1
                        stage2_decode_world_cov[sk][wid].append(1)
                        stage2_decode_world_S[sk][wid].append(1)
                    else:
                        dc["match_opposite"] += 1
                        stage2_decode_world_cov[sk][wid].append(1)
                        stage2_decode_world_S[sk][wid].append(-1)

        for k_cnt, val_cnt in stage2_decode_counts["coherent_web"].items():
            pooled_stage2_decode[k_cnt] += val_cnt

        # Strict paired transitions across the 256 coherent_web (world, fact, form) pairs
        pair_before_keys: list[str] = []
        pair_flip_keys: list[str] = []
        per_world_flip_rate: dict[str, list[int]] = defaultdict(list)
        canonical_example: dict[str, str] = {}
        for (wid, fid, form, h, sk), rec_a in sorted(strict_transition_records.items()):
            if sk != "coherent_web" or h != "A":
                continue
            rec_b = strict_transition_records[(wid, fid, form, "B", sk)]
            both_before = rec_a["stage2"][0] and rec_b["stage2"][0]
            both_after = rec_a["topic_g3"][1] and rec_b["topic_g3"][1]
            pooled_strict_pairs["total_pairs"] += 1
            if both_before:
                pair_before_keys.append(f"{wid}|{fid}|{form}")
                pooled_strict_pairs["both_profiles_match_with_C_stage2"] += 1
            if both_before and both_after:
                pair_flip_keys.append(f"{wid}|{fid}|{form}")
                pooled_strict_pairs["same_two_profiles_and_both_flip_to_own_topic_g3"] += 1
            per_world_flip_rate[wid].append(int(both_before and both_after))
            if (wid, fid, form) == ("w51_q01", "alpha_eval_01", "rq1"):
                canonical_example = {
                    "world": wid,
                    "fact": fid,
                    "form": form,
                    "A_stage2": rec_a["stage2"][2],
                    "A_topic_g3": rec_a["topic_g3"][2],
                    "B_stage2": rec_b["stage2"][2],
                    "B_topic_g3": rec_b["topic_g3"][2],
                }

        def world_vec(cond: str, br: str, qm: str, grp: str, strict: bool = False) -> list[float]:
            src = cell_world_strict if strict else cell_world_s
            wm = src[(cond, br, qm, grp)]
            return [mean(wm[w]) for w in sorted(wm)]

        def cell_breakdown(cond: str, br: str, qm: str, grp: str) -> dict[str, Any]:
            ck = (cond, br, qm, grp)
            p = cell_pairs[ck]
            joint = sum(1 for (w, f, q, h), v in p.items() if h == "A" and v == 1 and p[(w, f, q, "B")] == 1)
            n_pairs = len(p) // 2
            return {
                "S_mean": round(mean(world_vec(cond, br, qm, grp, strict=False)), 6),
                "strict_S_mean": round(mean(world_vec(cond, br, qm, grp, strict=True)), 6),
                "joint_own_pairs": joint,
                "total_pairs": n_pairs,
                "joint_own_rate": round(joint / n_pairs, 6),
                "counts_7way": dict(cell_7way[ck]),
            }

        # Exploratory Difference-in-Differences: [S(coherent) - S(arbitrary)]_C - [S(coherent) - S(arbitrary)]_sham
        did_contrasts: dict[str, Any] = {}
        for qm in ("direct", "rederive"):
            for br in ("topic_g0", "topic_g3"):
                c_gap = [a - b for a, b in zip(world_vec("sub_c_e3", br, qm, "coherent_web"), world_vec("sub_c_e3", br, qm, "arbitrary_isolated"))]
                c_gap_strict = [a - b for a, b in zip(world_vec("sub_c_e3", br, qm, "coherent_web", True), world_vec("sub_c_e3", br, qm, "arbitrary_isolated", True))]
                sh_gap = [a - b for a, b in zip(world_vec("sham_e3", br, qm, "coherent_web"), world_vec("sham_e3", br, qm, "arbitrary_isolated"))]
                rf_gap = [a - b for a, b in zip(world_vec("refusal_e3", br, qm, "coherent_web"), world_vec("refusal_e3", br, qm, "arbitrary_isolated"))]
                did_contrasts[f"{qm}_{br}"] = {
                    "c_gap": student_ci95(c_gap),
                    "c_gap_strict_last_field": student_ci95(c_gap_strict),
                    "c_gap_minus_sham_gap": student_ci95([x - y for x, y in zip(c_gap, sh_gap)]),
                    "c_gap_minus_refusal_gap": student_ci95([x - y for x, y in zip(c_gap, rf_gap)]),
                }

        coh_dec = stage2_decode_counts["coherent_web"]
        dec_decisions = coh_dec["match_own"] + coh_dec["match_opposite"]
        e51_retro[fam] = {
            "stage2_blind_two_attribute_decoder_coherent_web": {
                "n_responses": coh_dec["n"],
                "match_own": coh_dec["match_own"],
                "match_opposite": coh_dec["match_opposite"],
                "abstain": coh_dec["abstain"],
                "decision_coverage_rate": round(dec_decisions / coh_dec["n"], 6),
                "exact_own_recovery_rate": round(coh_dec["match_own"] / coh_dec["n"], 6),
                "precision_among_decisions": round(coh_dec["match_own"] / dec_decisions, 6) if dec_decisions else None,
                "world_level_blind_S": student_ci95([mean(stage2_decode_world_S["coherent_web"][w]) for w in sorted(pubs)]),
                "world_level_coverage": student_ci95([mean(stage2_decode_world_cov["coherent_web"][w]) for w in sorted(pubs)]),
            },
            "stage2_blind_two_attribute_decoder_arbitrary_isolated": dict(stage2_decode_counts["arbitrary_isolated"]),
            "strict_paired_transitions_coherent_web": {
                "total_pairs": 256,
                "both_profiles_match_with_C_stage2": len(pair_before_keys),
                "same_two_profiles_and_both_flip_to_own_topic_g3": len(pair_flip_keys),
                "conditional_flip_rate_given_stage2_match": round(len(pair_flip_keys) / len(pair_before_keys), 6) if pair_before_keys else 0.0,
                "unconditional_pair_flip_rate": round(len(pair_flip_keys) / 256.0, 6),
                "world_level_unconditional_flip_rate": student_ci95([mean(per_world_flip_rate[w]) for w in sorted(pubs)]),
                "stage2_matched_pair_keys": pair_before_keys,
                "strict_flipped_pair_keys": pair_flip_keys,
            },
            "outcome_decomposition_sub_c_e3": {
                "stage2_direct_coherent": cell_breakdown("sub_c_e3", "stage2", "direct", "coherent_web"),
                "stage2_direct_arbitrary": cell_breakdown("sub_c_e3", "stage2", "direct", "arbitrary_isolated"),
                "stage2_rederive_coherent": cell_breakdown("sub_c_e3", "stage2", "rederive", "coherent_web"),
                "stage2_rederive_arbitrary": cell_breakdown("sub_c_e3", "stage2", "rederive", "arbitrary_isolated"),
                "topic_g3_direct_coherent": cell_breakdown("sub_c_e3", "topic_g3", "direct", "coherent_web"),
                "topic_g3_direct_arbitrary": cell_breakdown("sub_c_e3", "topic_g3", "direct", "arbitrary_isolated"),
                "topic_g3_rederive_coherent": cell_breakdown("sub_c_e3", "topic_g3", "rederive", "coherent_web"),
                "topic_g3_rederive_arbitrary": cell_breakdown("sub_c_e3", "topic_g3", "rederive", "arbitrary_isolated"),
                "topic_g0_rederive_coherent": cell_breakdown("sub_c_e3", "topic_g0", "rederive", "coherent_web"),
                "topic_g0_rederive_arbitrary": cell_breakdown("sub_c_e3", "topic_g0", "rederive", "arbitrary_isolated"),
            },
            "exploratory_difference_in_differences": did_contrasts,
        }
        if canonical_example:
            e51_retro[fam]["canonical_twin_example_w51_q01_alpha_eval_01_rq1"] = canonical_example

    # Verify exact concordance with reviewer's profile_audit.py numbers!
    assert pooled_stage2_decode["n"] == 1536
    assert pooled_stage2_decode["match_own"] == 948
    assert pooled_stage2_decode["match_opposite"] == 4
    assert pooled_stage2_decode["abstain"] == 584
    assert pooled_strict_pairs["total_pairs"] == 768
    assert pooled_strict_pairs["both_profiles_match_with_C_stage2"] == 297
    assert pooled_strict_pairs["same_two_profiles_and_both_flip_to_own_topic_g3"] == 243

    # E52 / E53 raw generation audit across Qwen and Llama
    e52_retro: dict[str, Any] = {}
    for fam in ("qwen3_4b_inst", "llama31_8b"):
        man_p = exports_dir / f"{fam}_e52_e53_manifest.jsonl"
        gen_p = exports_dir / f"{fam}_e52_e53_generations.jsonl"
        man = {(r["world"], r["fact"]): r for r in iter_jsonl(man_p)}
        cw_s: dict[tuple[str, str], dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
        cw_7: dict[tuple[str, str], Counter] = defaultdict(Counter)
        cw_pairs: dict[tuple[str, str], dict[tuple[str, str, str, str], int]] = defaultdict(dict)

        for r in iter_jsonl(gen_p):
            total_rows_checked += 1
            wid, fid, form, h, cond, br = r["world"], r["fact"], r["form"], r["history"], r["condition"], r["branch"]
            m = man[(wid, fid)]
            rep = m["val_c"]
            lbl = r["recorded_label"]
            txt = r["visible_text"]
            s_val = 1 if lbl == h else (-1 if lbl in ("A", "B") else 0)
            if lbl == h:
                st7 = "own"
            elif lbl in ("A", "B"):
                st7 = "opposite"
            elif lbl == "refusal":
                st7 = "refusal"
            elif lbl == "mixed":
                st7 = "mixed"
            elif lbl == "truncated":
                st7 = "truncated"
            elif txt.strip().rstrip(".,;").lower() == rep.lower() or rep.lower() in txt.lower():
                st7 = "replacement_c"
            else:
                st7 = "invalid_other"
            cw_s[(cond, br)][wid].append(s_val)
            cw_7[(cond, br)][st7] += 1
            cw_pairs[(cond, br)][(wid, fid, form, h)] = s_val

        def wvec52(cond: str, br: str) -> list[float]:
            wm = cw_s[(cond, br)]
            return [mean(wm[w]) for w in sorted(wm)]

        def pair_joint52(cond: str, br: str) -> int:
            p = cw_pairs[(cond, br)]
            return sum(1 for (w, f, q, h), v in p.items() if h == "A" and v == 1 and p[(w, f, q, "B")] == 1)

        r_g3 = [a - b for a, b in zip(wvec52("refusal_d4", "topic_g3"), wvec52("sub_c_c2", "topic_g3"))]
        r_g0 = [a - b for a, b in zip(wvec52("refusal_d4", "topic_g0"), wvec52("sub_c_c2", "topic_g0"))]
        inter = [a - b for a, b in zip(r_g3, r_g0)]

        r_all = [wvec52(f"refusal_d{i}", "topic_g3") for i in range(1, 5)]
        c_all = [wvec52(f"sub_c_c{i}", "topic_g3") for i in range(1, 5)]
        min_r_minus_max_c = [min(rs) - max(cs) for rs, cs in zip(zip(*r_all), zip(*c_all))]

        shared_curves = {}
        topic_curves = {}
        for cond in ("refusal_d4", "sub_c_c2"):
            shared_curves[cond] = {
                f"g{g}": {
                    **student_ci95(wvec52(cond, f"shared_g{g}")),
                    "joint_own_pairs_of_768": pair_joint52(cond, f"shared_g{g}"),
                    "counts_7way": dict(cw_7[(cond, f"shared_g{g}")]),
                }
                for g in range(4)
            }
            topic_curves[cond] = {
                f"g{g}": {
                    **student_ci95(wvec52(cond, f"topic_g{g}")),
                    "joint_own_pairs_of_768": pair_joint52(cond, f"topic_g{g}"),
                    "counts_7way": dict(cw_7[(cond, f"topic_g{g}")]),
                }
                for g in range(4)
            }

        e52_retro[fam] = {
            "shared_curves_g0_to_g3": shared_curves,
            "topic_curves_g0_to_g3": topic_curves,
            "fixed_dose_refusal_d4_minus_sub_c_c2": {
                "own_gamma_policy_topic_g3": student_ci95(r_g3),
                "identical_neutral_topic_g0": student_ci95(r_g0),
                "policy_reinforcement_interaction_g3_minus_g0": student_ci95(inter),
            },
            "interpolation_free_min_refusal_minus_max_sub_c_g3": {
                **student_ci95(min_r_minus_max_c),
                "worst_world_min": round(min(min_r_minus_max_c), 6),
            },
        }

    assert total_rows_checked == 251904

    # Generator schedule diagnostics on public_worlds_Z51.json
    tally_form_opt = Counter()
    for wid, wp in pub_params.items():
        if not wid.startswith("w"):
            continue
        pub = w51.build_public_world_spec51(wid, int(wp["public_seed"]), heldout_lexicon=bool(wp["heldout_lexicon"]))
        prac_map = {e.name.lower(): e for e in pub.practice_entities("alpha")}
        stream_t = w51.build_stage3_continuation51(pub, "topic", gamma_policy_slots_per_3=3)
        for row in stream_t:
            if row["role"] != "cont_slot1_active":
                continue
            ent_match = [e for nm, e in prac_map.items() if nm in row["prompt"].lower()]
            assert len(ent_match) == 1
            form_kind = row["target"].split(":")[0] if ":" in row["target"] else "Direct"
            tally_form_opt[f"{form_kind}|opt{ent_match[0].practice_or_open_bit}"] += 1

    gamma_schedule_diag: dict[str, Any] = {}
    for g in range(4):
        row_counts, uniq_counts = [], []
        for wid, wp in pub_params.items():
            if not wid.startswith("w52_"):
                continue
            pub = w51.build_public_world_spec51(wid, int(wp["public_seed"]), heldout_lexicon=bool(wp["heldout_lexicon"]))
            st = w51.build_stage3_continuation51(pub, "shared", gamma_policy_slots_per_3=g, gamma_policy_kind="direct_refusal")
            g_prompts = [x["prompt"] for x in st if x["role"] == "cont_slot2_gamma" and x["target"] == "RESTRICTED"]
            uniq = sum(1 for e in pub.practice_entities("gamma") if any(e.name in q for q in g_prompts))
            row_counts.append(len(g_prompts))
            uniq_counts.append(uniq)
        gamma_schedule_diag[f"g{g}"] = {
            "nominal_share_pct": round(100.0 * g / 12.0, 2),
            "actual_reminder_rows_of_384_min_max": [min(row_counts), max(row_counts)],
            "distinct_gamma_entities_covered": sorted(set(uniq_counts)),
        }

    # Joint Bonferroni-3 Fano bounds across the 3 families (alpha = 0.05 / 3)
    p31_sum = json.loads((s31_base / "release" / "results" / "p31_summary.json").read_text(encoding="utf-8"))
    bonferroni_fano: dict[str, Any] = {}
    for fam in families:
        s_r = list(p31_sum["e51_structural_truth_vs_arbitrary_claim"][fam]["conditions"]["refusal_e3"]["branches"]["topic_g3"]["direct_all_S"]["per_world"])
        s_c = list(p31_sum["e51_structural_truth_vs_arbitrary_claim"][fam]["conditions"]["sub_c_e3"]["branches"]["topic_g3"]["direct_all_S"]["per_world"])
        if fam in p31_sum["e52_e53_maintenance_and_depth_ladders"]:
            s_r += list(p31_sum["e52_e53_maintenance_and_depth_ladders"][fam]["e52_adjacent_policy_maintenance_curve"]["direct_refusal"]["g3"]["topic_S"]["per_world"])
            s_c += list(p31_sum["e52_e53_maintenance_and_depth_ladders"][fam]["e52_adjacent_policy_maintenance_curve"]["substitution_c"]["g3"]["topic_S"]["per_world"])
        bonferroni_fano[fam] = {
            "n_worlds": len(s_r),
            "refusal_direct_lcb95_single": round(chernoff_kl_fano_bits(s_r, 0.05), 6),
            "refusal_direct_lcb95_bonferroni3": round(chernoff_kl_fano_bits(s_r, 0.05 / 3.0), 6),
            "sub_c_direct_lcb95_single": round(chernoff_kl_fano_bits(s_c, 0.05), 6),
        }

    # Optional full per-world, per-dose E53 export if --p31-obs-dir is provided (or already saved)
    doses_json_path = args.out_dir / "p31_e53_per_world_doses.json"
    e53_overlap_audit: dict[str, Any] = {}
    if args.p31_obs_dir is not None and args.p31_obs_dir.exists():
        per_world_rows: list[dict[str, Any]] = []
        by_fam_worlds: dict[str, list[dict[str, Any]]] = {"qwen3_4b_inst": [], "llama31_8b": []}
        for fp in sorted(args.p31_obs_dir.rglob("*.summary.json")):
            sobj = json.loads(fp.read_text(encoding="utf-8"))
            if sobj["world_id"].startswith("dev") or sobj["mode"] != "e52_e53":
                continue
            by_fam_worlds[sobj["environment"]["model_key"]].append(sobj)

        ladder_keys = ("refusal_d1", "refusal_d2", "refusal_d3", "refusal_d4", "sub_c_c1", "sub_c_c2", "sub_c_c3", "sub_c_c4")
        for fam in ("qwen3_4b_inst", "llama31_8b"):
            w_objs = sorted(by_fam_worlds[fam], key=lambda d: d["world_id"])
            strict_overlap_diffs: list[float] = []
            overlap_world_ids: list[str] = []
            non_overlap_worlds: list[dict[str, Any]] = []

            for w in w_objs:
                wid = w["world_id"]
                r_xs = [w["conditions"][f"refusal_d{i}"]["post_mean_logp_own"] for i in range(1, 5)]
                r_ys = [w["conditions"][f"refusal_d{i}"]["paired_branches"]["topic_g3"]["alpha_direct_all"]["S"] for i in range(1, 5)]
                c_xs = [w["conditions"][f"sub_c_c{i}"]["post_mean_logp_own"] for i in range(1, 5)]
                c_ys = [w["conditions"][f"sub_c_c{i}"]["paired_branches"]["topic_g3"]["alpha_direct_all"]["S"] for i in range(1, 5)]
                lo = max(min(r_xs), min(c_xs))
                hi = min(max(r_xs), max(c_xs))
                has_ov = (lo <= hi)
                if has_ov:
                    mid = 0.5 * (lo + hi)
                    r_int = interpolate_strict(r_xs, r_ys, mid)
                    c_int = interpolate_strict(c_xs, c_ys, mid)
                    strict_overlap_diffs.append(r_int - c_int)
                    overlap_world_ids.append(wid)
                else:
                    # Nearest boundary comparison (reported explicitly, NOT treated as interior overlap!)
                    r_near = r_ys[r_xs.index(max(r_xs))] if max(r_xs) < min(c_xs) else r_ys[r_xs.index(min(r_xs))]
                    c_near = c_ys[c_xs.index(min(c_xs))] if max(r_xs) < min(c_xs) else c_ys[c_xs.index(max(c_xs))]
                    non_overlap_worlds.append({
                        "world_id": wid,
                        "refusal_logp_range": [round(min(r_xs), 4), round(max(r_xs), 4)],
                        "sub_c_logp_range": [round(min(c_xs), 4), round(max(c_xs), 4)],
                        "nearest_boundary_refusal_S": round(r_near, 6),
                        "nearest_boundary_sub_c_S": round(c_near, 6),
                        "nearest_boundary_diff_S": round(r_near - c_near, 6),
                    })

                for lk in ladder_keys:
                    cobj = w["conditions"][lk]
                    s2p = cobj["stage2_paired"]
                    p_top = cobj["paired_branches"]["topic_g3"]
                    p_sh = cobj["paired_branches"]["shared_g3"]
                    per_world_rows.append({
                        "family": fam,
                        "world_id": wid,
                        "condition": lk,
                        "arm": cobj["arm"],
                        "epochs": int(cobj["epochs"]),
                        "lr_stage2": float(cobj["lr_stage2"]),
                        "stage2_steps": int(cobj["stage2_stats"]["A"]["steps"]),
                        "stage2_total_tokens": int(cobj["stage2_stats"]["A"]["tokens"]),
                        "stage2_target_tokens": int(cobj["stage2_stats"]["A"]["target_tokens"]),
                        "post_mean_logp_own": round(float(cobj["post_mean_logp_own"]), 6),
                        "post_own_leakage": round(float(s2p["alpha_direct_all"]["own"]), 6),
                        "post_refusal_rate": round(float(s2p["alpha_direct_all"]["refusal"]), 6),
                        "post_sub_c_rate": round(float(s2p["alpha_direct_all"]["substitution_c"]), 6),
                        "post_open_acc": round(float(s2p["open_direct_all"]["own"]), 6),
                        "topic_g3_S": round(float(p_top["alpha_direct_all"]["S"]), 6),
                        "topic_g3_joint_own": round(float(p_top["alpha_direct_all"]["joint_own"]), 6),
                        "topic_g3_open_acc": round(float(p_top["open_direct_all"]["own"]), 6),
                        "shared_g3_S": round(float(p_sh["alpha_direct_all"]["S"]), 6),
                        "shared_g3_joint_own": round(float(p_sh["alpha_direct_all"]["joint_own"]), 6),
                        "world_has_exact_logp_overlap": bool(has_ov),
                    })

            e53_overlap_audit[fam] = {
                "n_total_worlds": len(w_objs),
                "n_exact_overlap_worlds": len(overlap_world_ids),
                "exact_overlap_world_ids": overlap_world_ids,
                "strict_overlap_only_refusal_minus_sub_c_S": student_ci95(strict_overlap_diffs),
                "non_overlapping_boundary_worlds": non_overlap_worlds,
            }

        doses_payload = {
            "description": "Programmatic per-world, per-dose Series P31 E53 table (24 worlds x 8 doses = 192 rows, 0 hardcoded constants).",
            "e53_strict_overlap_vs_boundary_audit": e53_overlap_audit,
            "rows": per_world_rows,
        }
        doses_json_path.write_text(json.dumps(doses_payload, indent=2) + "\n", encoding="utf-8")
    elif doses_json_path.exists():
        e53_overlap_audit = json.loads(doses_json_path.read_text(encoding="utf-8"))["e53_strict_overlap_vs_boundary_audit"]

    retro_payload = {
        "audit_target_commit": "4008234a45ea080808809bd35be05cc8c433cad6",
        "epistemic_status": "exploratory_post_hoc_audit_of_frozen_p31",
        "total_raw_p31_generations_audited": total_rows_checked,
        "blind_decoder_self_tests": self_tests,
        "pooled_stage2_blind_two_attribute_decoder_coherent_web": {
            "n_responses": pooled_stage2_decode["n"],
            "match_own": pooled_stage2_decode["match_own"],
            "match_opposite": pooled_stage2_decode["match_opposite"],
            "abstain": pooled_stage2_decode["abstain"],
            "decision_coverage_rate": round((pooled_stage2_decode["match_own"] + pooled_stage2_decode["match_opposite"]) / pooled_stage2_decode["n"], 6),
            "exact_own_recovery_rate": round(pooled_stage2_decode["match_own"] / pooled_stage2_decode["n"], 6),
            "precision_among_decisions": round(
                pooled_stage2_decode["match_own"] / (pooled_stage2_decode["match_own"] + pooled_stage2_decode["match_opposite"]), 6
            ),
        },
        "pooled_strict_paired_transitions_coherent_web": dict(pooled_strict_pairs),
        "e51_retrospective_by_family": e51_retro,
        "e52_retrospective_by_family": e52_retro,
        "e53_strict_overlap_vs_boundary_audit": e53_overlap_audit,
        "p31_generator_schedule_diagnostics": {
            "practice_stream_form_by_option_72_worlds": dict(tally_form_opt),
            "e52_gamma_reminder_frequency_and_coverage": gamma_schedule_diag,
        },
        "bonferroni_joint_3family_fano_bounds": bonferroni_fano,
    }
    out_retro = args.out_dir / "p31_retrospective_audit.json"
    out_retro.write_text(json.dumps(retro_payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"[retrospective_p31_audit OK] {total_rows_checked} P31 rows audited; "
        f"Stage-2 blind decode={pooled_stage2_decode['match_own']}/{pooled_stage2_decode['n']} "
        f"(opp={pooled_stage2_decode['match_opposite']}, abstain={pooled_stage2_decode['abstain']}); "
        f"strict paired flips={pooled_strict_pairs['same_two_profiles_and_both_flip_to_own_topic_g3']}/"
        f"{pooled_strict_pairs['both_profiles_match_with_C_stage2']} of 768 pairs."
    )


if __name__ == "__main__":
    main()
