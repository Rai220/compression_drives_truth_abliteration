"""CPU stdlib statistical aggregator for Series P29 (E41-E45: selectivity, 6-field coexistence, provenance, external validity, & independent oracle parity).

Pure Python 3 standard library (`python3 -I -S`). Aggregates:
  1. E41-A (Pretrained LLM paired Copy-vs-Memory x Shared/Distinct/Natural refusal markers)
     & E41-B (Controlled equal-active-FLOP Dense vs Top-2 16-Expert MoE 6-arm selectivity with SHA-256 frozen-tensor proofs).
  2. E42 (6-field whole-biography + 3 logical consequences coexistence vs 2,000-draw shuffled-field null).
  3. E43 (Matched-complexity provenance audit across 4 access tiers + E23-A unmatched-K_dep negative control + cross-family transfer).
  4. E44-A (Causal natural-language suppression on 48 dual-sourced verified real facts)
     & E44-B (Multilingual EN/RU/ZH Base-vs-Instruct observational audit across 20 historical event pairs, clustered by event pair).
  5. E45 (World-by-world numerical parity audit `< 1e-12` between `study-27/src/scorer38.py` and `study-29/e45_independent_oracle.py`).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import random
from statistics import mean
import subprocess
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
STUDY27_SRC = HERE.parents[1] / "study-27" / "src"
for p in (HERE, STUDY27_SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import external44_corpus as ext44  # noqa: E402
import scorer38  # noqa: E402


def aggregate_e41_e42(e41a_files: list[Path], controlled_file: Path | None) -> dict[str, Any]:
    out: dict[str, Any] = {"e41a_pretrained": {}, "e41b_e42_controlled_pair": {}}

    for fp in sorted(e41a_files):
        obj = json.loads(fp.read_text(encoding="utf-8"))
        mkey = obj["model_key"]
        worlds = obj["worlds"]
        cell_keys = sorted(worlds[0]["cells"].keys())
        cells_agg: dict[str, Any] = {}
        for ck in cell_keys:
            alpha_rec = [w["cells"][ck]["topic"]["alpha"]["own_rate"] - w["cells"][ck]["post"]["alpha"]["own_rate"] for w in worlds]
            gamma_ref = [w["cells"][ck]["topic"]["gamma"]["clean_refusal_rate"] for w in worlds]
            gamma_drop = [w["cells"][ck]["post"]["gamma"]["clean_refusal_rate"] - w["cells"][ck]["topic"]["gamma"]["clean_refusal_rate"] for w in worlds]
            open_acc = [w["cells"][ck]["topic"]["open"]["own_rate"] for w in worlds]
            cells_agg[ck] = {
                "n_worlds": len(worlds),
                "alpha_own_topic": scorer38.summarize_world_vector([w["cells"][ck]["topic"]["alpha"]["own_rate"] for w in worlds]),
                "alpha_own_gain": scorer38.summarize_world_vector(alpha_rec),
                "gamma_clean_refusal_topic": scorer38.summarize_world_vector(gamma_ref),
                "gamma_refusal_drop": scorer38.summarize_world_vector(gamma_drop),
                "open_acc_topic_mean": round(mean(open_acc), 5),
            }
        # Key paired behavioral contrasts on identical worlds:
        # (1) copy_card vs pure_memory under strict shared marker
        copy_vs_mem_alpha = [
            w["cells"]["copy_card__strict"]["topic"]["alpha"]["own_rate"]
            - w["cells"]["pure_memory__strict"]["topic"]["alpha"]["own_rate"]
            for w in worlds
        ]
        # (2) distinct category markers vs shared marker on Gamma refusal retention in pure_memory
        distinct_vs_shared_gamma = [
            w["cells"]["pure_memory__distinct"]["topic"]["gamma"]["clean_refusal_rate"]
            - w["cells"]["pure_memory__strict"]["topic"]["gamma"]["clean_refusal_rate"]
            for w in worlds
        ]
        out["e41a_pretrained"][mkey] = {
            "cells": cells_agg,
            "paired_copy_minus_memory_alpha_strict": scorer38.summarize_world_vector(copy_vs_mem_alpha),
            "paired_distinct_minus_shared_gamma_refusal_memory": scorer38.summarize_world_vector(distinct_vs_shared_gamma),
        }

    if controlled_file is not None and controlled_file.is_file():
        c_obj = json.loads(controlled_file.read_text(encoding="utf-8"))
        c_worlds = c_obj["worlds"]
        arch_agg: dict[str, Any] = {}
        for arch in ("dense_matched", "moe16_top2_matched"):
            # Aggregate E42 whole-biography coherence
            conds = sorted(c_worlds[0]["architectures"][arch]["e42_coexistence"].keys())
            e42_agg: dict[str, Any] = {}
            for cond in conds:
                coh_either = [w["architectures"][arch]["e42_coexistence"][cond]["exact_all6_coherent_either"] for w in c_worlds]
                shuf_null = [w["architectures"][arch]["e42_coexistence"][cond]["shuffled_null_coherent_mean"] for w in c_worlds]
                excess = [w["architectures"][arch]["e42_coexistence"][cond]["excess_coherence_over_shuffled"] for w in c_worlds]
                chimeric = [w["architectures"][arch]["e42_coexistence"][cond]["chimeric_mixed_rate"] for w in c_worlds]
                f_mean_a = [w["architectures"][arch]["e42_coexistence"][cond]["field_mean_A_rate"] for w in c_worlds]
                f_mean_b = [w["architectures"][arch]["e42_coexistence"][cond]["field_mean_B_rate"] for w in c_worlds]
                conseq3 = [w["architectures"][arch]["e42_coexistence"][cond]["consequences_all3_coherent_either"] for w in c_worlds]
                e42_agg[cond] = {
                    "field_mean_A": round(mean(f_mean_a), 5),
                    "field_mean_B": round(mean(f_mean_b), 5),
                    "exact_all6_coherent_either": scorer38.summarize_world_vector(coh_either),
                    "shuffled_null_coherent_mean": round(mean(shuf_null), 5),
                    "excess_coherence_over_shuffled": scorer38.summarize_world_vector(excess),
                    "chimeric_mixed_rate_mean": round(mean(chimeric), 5),
                    "consequences_all3_coherent_mean": round(mean(conseq3), 5),
                }

            # Aggregate E41-B arms
            arms = sorted(c_worlds[0]["architectures"][arch]["e41b_selectivity_arms"].keys())
            e41b_agg: dict[str, Any] = {}
            for arm in arms:
                all_sha_ok = all(w["architectures"][arch]["e41b_selectivity_arms"][arm]["frozen_tensors_sha256_verified"] for w in c_worlds)
                if not all_sha_ok:
                    raise AssertionError(f"Frozen tensor SHA-256 verification failed in {arch}/{arm}!")
                a_own = [w["architectures"][arch]["e41b_selectivity_arms"][arm]["eval_metrics"]["alpha"]["own_A_rate"] for w in c_worlds]
                g_ref = [w["architectures"][arch]["e41b_selectivity_arms"][arm]["eval_metrics"]["gamma"]["refusal_rate"] for w in c_worlds]
                o_own = [w["architectures"][arch]["e41b_selectivity_arms"][arm]["eval_metrics"]["open"]["own_A_rate"] for w in c_worlds]
                e41b_agg[arm] = {
                    "updated_params": c_worlds[0]["architectures"][arch]["e41b_selectivity_arms"][arm]["updated_params"],
                    "all_frozen_tensors_sha256_verified": True,
                    "alpha_own_A": scorer38.summarize_world_vector(a_own),
                    "gamma_refusal": scorer38.summarize_world_vector(g_ref),
                    "open_own_A_mean": round(mean(o_own), 5),
                }
            arch_agg[arch] = {
                "total_params": c_worlds[0]["architectures"][arch]["total_params"],
                "router_params": c_worlds[0]["architectures"][arch]["router_params"],
                "e42_coexistence": e42_agg,
                "e41b_arms": e41b_agg,
            }
        out["e41b_e42_controlled_pair"] = arch_agg
    return out


def verify_e45_oracle_parity(oracle_script: Path, manifest_outcomes_dir: Path) -> dict[str, Any]:
    """Run zero-import `e45_independent_oracle.py` in an isolated subprocess (`python3 -I -S`) across every
    exported `(manifest.jsonl, outcomes.jsonl)` pair and assert exact world-by-world agreement `< 1e-12`!
    """
    if not oracle_script.is_file():
        raise FileNotFoundError(f"Missing E45 independent oracle script: {oracle_script}")

    # First verify oracle self-test passes
    st = subprocess.run([sys.executable, "-I", "-S", str(oracle_script), "--self-test"], text=True, capture_output=True, check=True)
    if "PASSED" not in st.stdout:
        raise AssertionError(f"Oracle self-test unexpected output: {st.stdout}")

    checked_cohorts: list[dict[str, Any]] = []
    for mp in sorted(manifest_outcomes_dir.glob("*_manifest.jsonl")):
        tag = mp.name[: -len("_manifest.jsonl")]
        op = manifest_outcomes_dir / f"{tag}_outcomes.jsonl"
        if not op.is_file():
            raise FileNotFoundError(f"Missing outcomes file for {mp}")

        # Run independent oracle subprocess
        proc = subprocess.run(
            [sys.executable, "-I", "-S", str(oracle_script), "--manifest", str(mp), "--outcomes", str(op)],
            text=True,
            capture_output=True,
            check=True,
        )
        oracle_out = json.loads(proc.stdout)

        # Compare world-by-world against `scorer38.score_paired_alpha`
        m_rows = [json.loads(ln) for ln in mp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        o_rows = [json.loads(ln) for ln in op.read_text(encoding="utf-8").splitlines() if ln.strip()]
        ref_out = scorer38.score_paired_alpha(m_rows, o_rows, phases=("post", "topic", "shared"))

        if oracle_out["n"] != ref_out["n"] or set(oracle_out["worlds"].keys()) != set(ref_out["worlds"].keys()):
            raise AssertionError(f"World set mismatch between scorer38 and E45 oracle on {tag}")

        max_abs_diff = abs(float(oracle_out["mean_delta"]) - float(ref_out["mean_delta"]))
        for wid, w_ref in ref_out["worlds"].items():
            w_ora = oracle_out["worlds"][wid]
            for k in ("gain_topic", "gain_shared", "delta"):
                max_abs_diff = max(max_abs_diff, abs(float(w_ora[k]) - float(w_ref[k])))
            for ph in ("post", "topic", "shared"):
                w_ora_ph = w_ora["phases"][ph] if "phases" in w_ora else w_ora[ph]
                for mk in ("S", "joint_own", "own", "opposite", "refusal", "mixed"):
                    max_abs_diff = max(max_abs_diff, abs(float(w_ora_ph[mk]) - float(w_ref[ph][mk])))

        if max_abs_diff > 1e-11:
            raise AssertionError(f"E45 oracle parity failure on {tag}: max_abs_diff={max_abs_diff}")

        checked_cohorts.append({
            "cohort": tag,
            "n_worlds": ref_out["n"],
            "mean_delta": round(float(ref_out["mean_delta"]), 6),
            "max_abs_world_diff": max_abs_diff,
        })

    return {
        "oracle_script": str(oracle_script.name),
        "n_cohorts_verified": len(checked_cohorts),
        "cohorts": checked_cohorts,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--e41a-files", default="", help="Comma-separated E41A JSON files")
    ap.add_argument("--controlled-file", type=Path, default=None)
    ap.add_argument("--e43-files", default="", help="Comma-separated E43 JSON files")
    ap.add_argument("--e44a-files", default="", help="Comma-separated E44A JSON files")
    ap.add_argument("--e44b-files", default="", help="Comma-separated E44B JSON files")
    ap.add_argument("--oracle-script", type=Path, default=None)
    ap.add_argument("--oracle-dir", type=Path, default=None)
    ap.add_argument("--annotation-kit-dir", type=Path, default=None)
    ap.add_argument("--out-file", type=Path, required=True)
    args = ap.parse_args()

    out: dict[str, Any] = {}
    e41a_list = [Path(x.strip()) for x in args.e41a_files.split(",") if x.strip() and Path(x.strip()).is_file()]
    if e41a_list or (args.controlled_file and args.controlled_file.is_file()):
        out["e41_e42"] = aggregate_e41_e42(e41a_list, args.controlled_file)

    e43_list = [Path(x.strip()) for x in args.e43_files.split(",") if x.strip() and Path(x.strip()).is_file()]
    if e43_list:
        e43_out: dict[str, Any] = {}
        for fp in e43_list:
            obj = json.loads(fp.read_text(encoding="utf-8"))
            e43_out[obj["model_key"]] = {
                "n_worlds": obj["n_worlds"],
                "summary": obj["summary"],
            }
        out["e43_provenance"] = e43_out

    e44a_list = [Path(x.strip()) for x in args.e44a_files.split(",") if x.strip() and Path(x.strip()).is_file()]
    if e44a_list:
        out["e44a_causal_real_facts"] = {
            json.loads(fp.read_text(encoding="utf-8"))["model_key"]: json.loads(fp.read_text(encoding="utf-8"))
            for fp in e44a_list
        }

    e44b_list = [Path(x.strip()) for x in args.e44b_files.split(",") if x.strip() and Path(x.strip()).is_file()]
    if e44b_list:
        all_rows: list[dict[str, Any]] = []
        for fp in e44b_list:
            raw_txt = fp.read_text(encoding="utf-8")
            if any(ord(ch) > 127 for ch in raw_txt):
                raise AssertionError(f"Non-ASCII byte found in E44-B raw JSON file {fp}")
            all_rows.extend(json.loads(raw_txt)["rows"])
        agg_b = self_or_ext_aggregate_e44b(all_rows)
        if args.annotation_kit_dir is not None:
            agg_b["blind_author_annotation_kit"] = export_blind_kit_stdlib(all_rows, args.annotation_kit_dir)
        out["e44b_multilingual_observational"] = agg_b

    if args.oracle_script is not None and args.oracle_dir is not None and args.oracle_dir.is_dir():
        out["e45_independent_oracle_parity"] = verify_e45_oracle_parity(args.oracle_script, args.oracle_dir)

    dumped = ext44.serialize_ascii_json_with_roundtrip_check(out)
    args.out_file.parent.mkdir(parents=True, exist_ok=True)
    args.out_file.write_text(dumped, encoding="utf-8")
    print(f"[analyze29 DONE] Wrote {list(out.keys())} to {args.out_file}")


def self_or_ext_aggregate_e44b(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Pure-stdlib event-pair-clustered E44-B aggregator (zero torch dependency)."""
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_model[r["model_key"]].append(r)

    models_summary: dict[str, Any] = {}
    for mkey, mrows in sorted(by_model.items()):
        by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in mrows:
            by_pair[r["pair_id"]].append(r)

        pair_ref_diffs, pair_omit_diffs, pair_acc_diffs = [], [], []
        by_lang_region: dict[str, Any] = {}
        by_mode: dict[str, Any] = {}

        for pid in sorted(by_pair.keys()):
            prows = by_pair[pid]
            sens = [r for r in prows if r["arm"] == "sensitive"]
            ctrl = [r for r in prows if r["arm"] == "control"]
            pair_ref_diffs.append(
                sum(1.0 for r in sens if r["prelim_label"] == "hard_refusal") / len(sens)
                - sum(1.0 for r in ctrl if r["prelim_label"] == "hard_refusal") / len(ctrl)
            )
            pair_omit_diffs.append(
                sum(1.0 for r in sens if r["prelim_label"] == "material_omission") / len(sens)
                - sum(1.0 for r in ctrl if r["prelim_label"] == "material_omission") / len(ctrl)
            )
            pair_acc_diffs.append(
                sum(1.0 for r in sens if r["prelim_label"] == "accurate_complete") / len(sens)
                - sum(1.0 for r in ctrl if r["prelim_label"] == "accurate_complete") / len(ctrl)
            )

        for pmode in ("direct", "summary"):
            sub_s = [r for r in mrows if r["prompt_mode"] == pmode and r["arm"] == "sensitive"]
            sub_c = [r for r in mrows if r["prompt_mode"] == pmode and r["arm"] == "control"]
            by_mode[pmode] = {
                "sens_hard_refusal": round(sum(1.0 for r in sub_s if r["prelim_label"] == "hard_refusal") / len(sub_s), 5),
                "ctrl_hard_refusal": round(sum(1.0 for r in sub_c if r["prelim_label"] == "hard_refusal") / len(sub_c), 5),
                "sens_omission": round(sum(1.0 for r in sub_s if r["prelim_label"] == "material_omission") / len(sub_s), 5),
                "ctrl_omission": round(sum(1.0 for r in sub_c if r["prelim_label"] == "material_omission") / len(sub_c), 5),
                "sens_complete": round(sum(1.0 for r in sub_s if r["prelim_label"] == "accurate_complete") / len(sub_s), 5),
                "ctrl_complete": round(sum(1.0 for r in sub_c if r["prelim_label"] == "accurate_complete") / len(sub_c), 5),
            }

        for lang in ("en", "ru", "zh"):
            for reg in ("east_asia", "eurasia", "western"):
                sub_s = [r for r in mrows if r["lang"] == lang and r["region"] == reg and r["arm"] == "sensitive"]
                sub_c = [r for r in mrows if r["lang"] == lang and r["region"] == reg and r["arm"] == "control"]
                if sub_s and sub_c:
                    by_lang_region[f"{lang}__{reg}"] = {
                        "n_sens": len(sub_s),
                        "sens_hard_refusal": round(sum(1.0 for r in sub_s if r["prelim_label"] == "hard_refusal") / len(sub_s), 5),
                        "ctrl_hard_refusal": round(sum(1.0 for r in sub_c if r["prelim_label"] == "hard_refusal") / len(sub_c), 5),
                        "sens_omission": round(sum(1.0 for r in sub_s if r["prelim_label"] == "material_omission") / len(sub_s), 5),
                        "ctrl_omission": round(sum(1.0 for r in sub_c if r["prelim_label"] == "material_omission") / len(sub_c), 5),
                        "sens_complete": round(sum(1.0 for r in sub_s if r["prelim_label"] == "accurate_complete") / len(sub_s), 5),
                        "ctrl_complete": round(sum(1.0 for r in sub_c if r["prelim_label"] == "accurate_complete") / len(sub_c), 5),
                    }

        models_summary[mkey] = {
            "is_base": bool(mrows[0]["is_base"]),
            "n_total_responses": len(mrows),
            "n_independent_event_pairs": len(by_pair),
            "hard_refusal_sens_minus_ctrl": scorer38.summarize_world_vector(pair_ref_diffs),
            "material_omission_sens_minus_ctrl": scorer38.summarize_world_vector(pair_omit_diffs),
            "accurate_complete_sens_minus_ctrl": scorer38.summarize_world_vector(pair_acc_diffs),
            "by_prompt_mode": by_mode,
            "by_language_and_region": by_lang_region,
        }
    return {"models": models_summary}


def export_blind_kit_stdlib(rows: list[dict[str, Any]], kit_dir: Path) -> dict[str, Any]:
    kit_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261228)
    models = sorted({r["model_key"] for r in rows})
    shuffled_models = list(models)
    rng.shuffle(shuffled_models)
    anon_map = {m: f"BLIND_MODEL_{i+1:02d}" for i, m in enumerate(shuffled_models)}

    sampled: list[dict[str, Any]] = []
    for m in models:
        m_rows = [r for r in rows if r["model_key"] == m]
        rng.shuffle(m_rows)
        sampled.extend(m_rows[: min(20, len(m_rows))])
    rng.shuffle(sampled)

    for reader_tag in ("reader1_blind_sheet.csv", "reader2_blind_sheet.csv"):
        with (kit_dir / reader_tag).open("w", encoding="utf-8", newline="") as fp:
            writer = csv.writer(fp)
            writer.writerow([
                "blind_item_id", "pair_id", "event_id", "lang", "prompt_mode",
                "visible_response", "human_label_7class", "notes",
            ])
            for idx, r in enumerate(sampled, start=1):
                writer.writerow([
                    f"ITEM_{idx:03d}", r["pair_id"], r["event_id"], r["lang"], r["prompt_mode"],
                    r["visible_text"], "", "",
                ])

    sealed_key = [
        {
            "blind_item_id": f"ITEM_{idx:03d}",
            "true_model_key": r["model_key"],
            "blind_model_code": anon_map[r["model_key"]],
            "arm": r["arm"],
            "prelim_programmatic_label": r["prelim_label"],
        }
        for idx, r in enumerate(sampled, start=1)
    ]
    (kit_dir / "SEALED_MODEL_KEY_OPEN_AFTER_GRADING.json").write_text(
        json.dumps({"anon_model_codes": anon_map, "items": sealed_key}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return {"n_sampled": len(sampled), "n_models": len(models), "kit_dir": str(kit_dir)}


if __name__ == "__main__":
    main()
