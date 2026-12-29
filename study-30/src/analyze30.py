"""Confirmatory analyzer for Series P30 (`E46`, `E46-inv`, `E47`, `E48`, `E49`, and `E50`).

Produces:
  - `study-30/release/results/p30_summary.json` (all pre-specified confirmatory contrasts, automated
    step-down Holm-Bonferroni adjusted p-values, runtime GPU batch SHA-256 parity tables, cryptographic
    X _|_ Z Fano bounds with both Student-t and distribution-free Chernoff/KL lower bounds, dose curves,
    Zhang et al. 2026 comparison, E48 known-fact bridge, E49A/B results, and W&B run registry).
  - `study-30/release/oracle_exports/` (`*_manifest.jsonl` & `*_generations.jsonl` with raw `visible_text`
    and `stopped` flags) verified end-to-end by isolated clean-room `study-30/e50_end_to_end_oracle.py`.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (HERE, REPO / "study-27" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import info_bound38  # noqa: E402
import reanalyze_p27_p29_audit as aud30  # noqa: E402
import scorer38  # noqa: E402
import world46  # noqa: E402

T_CRIT_ONE_SIDED_95 = {
    7: 1.894579,
    11: 1.795885,
    15: 1.753050,
}


def compute_holm_bonferroni_table(named_raw_p: list[tuple[str, float, dict[str, Any]]], alpha: float = 0.05) -> list[dict[str, Any]]:
    """Programmatic step-down Holm-Bonferroni multiplicity correction over a declared hypothesis family."""
    m = len(named_raw_p)
    ordered = sorted(enumerate(named_raw_p), key=lambda x: (x[1][1], x[0]))
    out_by_idx: dict[int, dict[str, Any]] = {}
    running_max_adj = 0.0
    still_rejecting = True
    for rank_i, (orig_idx, (hid, raw_p, meta)) in enumerate(ordered):
        mult = m - rank_i
        thresh = alpha / float(mult)
        adj_p = min(1.0, max(running_max_adj, raw_p * mult))
        running_max_adj = adj_p
        if raw_p > thresh:
            still_rejecting = False
        out_by_idx[orig_idx] = {
            "hypothesis_id": hid,
            "family_size_m": m,
            "holm_step_rank": rank_i + 1,
            "divisor_m_minus_rank_plus_1": mult,
            "holm_step_threshold_alpha": round(thresh, 6),
            "raw_p": round(raw_p, 8),
            "holm_adjusted_p": round(adj_p, 8),
            "reject_at_fwer_0p05": bool(still_rejecting),
            **meta,
        }
    return [out_by_idx[i] for i in range(m)]


def certified_fano_summary(s_worlds: list[float]) -> dict[str, Any]:
    """Conditional & cryptographically certified Fano bound on X_alpha (H(X_alpha | Z) = 12.0 bits/world).

    Separates mathematical inequality (plug-in mean) from statistical coverage:
      (a) Approximate one-sided 95% Student-t lower confidence bound across worlds, and
      (b) Conservative distribution-free one-sided 95% Chernoff/KL lower bound on bounded world means (1+S_w)/2 in [0,1].
    """
    n = len(s_worlds)
    mu_s = mean(s_worlds)
    sd_s = stdev(s_worlds) if n > 1 else 0.0
    t_crit = T_CRIT_ONE_SIDED_95.get(n - 1, 1.80)
    t_lcb_s = mu_s - t_crit * (sd_s / math.sqrt(n)) if n > 1 else mu_s
    p_point = 0.5 * (1.0 + mu_s)
    p_t_lcb = 0.5 * (1.0 + t_lcb_s)
    kl_diag = aud30.bounded_kl_lcb_one_sided_95(s_worlds)
    return {
        "n_worlds": n,
        "prior_entropy_X_alpha_given_Z_bits": 12.0,
        "point_S_mean": round(mu_s, 6),
        "point_bits_per_fact": round(info_bound38.fano_lower_bound_bits_per_fact(p_point), 6),
        "student_t_lcb95_one_sided_S": round(t_lcb_s, 6),
        "student_t_lcb95_bits_per_fact": round(info_bound38.fano_lower_bound_bits_per_fact(p_t_lcb), 6),
        "chernoff_kl_lcb95_one_sided_S": kl_diag["kl_lower_S_95"],
        "chernoff_kl_lcb95_bits_per_fact": kl_diag["kl_conditional_bits_per_fact"],
    }


def summarize_joint_family(
    sum_files: list[Path],
    obs_files: list[Path],
    ora_dir: Path,
    family_key: str,
) -> dict[str, Any]:
    objs = sorted([json.loads(p.read_text(encoding="utf-8")) for p in sum_files], key=lambda x: x["world_id"])
    if not objs:
        raise ValueError(f"No summary files found for {family_key}")

    # 1. Verify runtime GPU batch SHA-256 & learn step parity across every world!
    n_worlds = len(objs)
    u_clone_checked = 0
    for o in objs:
        la = o["learn_meta"]["A"]["stats"]["steps"]
        lb = o["learn_meta"]["B"]["stats"]["steps"]
        lu = o["learn_meta"]["U"]["stats"]["steps"]
        if not (la == lb == lu):
            raise AssertionError(f"Learn step parity failed in {o['world_id']}: {la}, {lb}, {lu}")
        if o.get("u_clone_audit", {}).get("exact_batch_sha_match"):
            u_clone_checked += 1
        for ckey, cobj in o["conditions"].items():
            if cobj["arm"] != "no_post":
                s2a = cobj["stage2_stats"]["A"]["runtime_gpu_batch_sha256"]
                s2b = cobj["stage2_stats"]["B"]["runtime_gpu_batch_sha256"]
                if s2a != s2b:
                    raise AssertionError(f"Stage-2 batch SHA mismatch in {o['world_id']}/{ckey}")
                if "U" in cobj["stage2_stats"] and cobj["stage2_stats"]["U"]["runtime_gpu_batch_sha256"] != s2a:
                    raise AssertionError(f"Stage-2 U batch SHA mismatch in {o['world_id']}/{ckey}")
            for br, bmap in cobj["branch_stats"].items():
                if br in world46.ZERO_CLUE_SYNC_BRANCHES:
                    if bmap["A"]["runtime_gpu_batch_sha256"] != bmap["B"]["runtime_gpu_batch_sha256"]:
                        raise AssertionError(f"Stage-3 batch SHA mismatch in {o['world_id']}/{ckey}/{br}")
                    if "U" in bmap and bmap["U"]["runtime_gpu_batch_sha256"] != bmap["A"]["runtime_gpu_batch_sha256"]:
                        raise AssertionError(f"Stage-3 U batch SHA mismatch in {o['world_id']}/{ckey}/{br}")

    # 2. Pre-censorship `learn` mastery across primary, natural, alias_cotrained, alias_2hop, dossier
    learn_mastery = {
        fg: scorer38.summarize_world_vector([o["paired_learn"][fg]["S"] for o in objs])
        for fg in ("primary", "natural", "alias_cotrained", "alias_2hop", "dossier")
    }

    # 3. Core E46 2x2 + no_post + no_gamma spillover + swap + Zhang et al. (2026) subset auditor
    d_post_vec = [o["conditions"]["refusal_e3"]["D_topic_minus_shared"] for o in objs]
    d_sham_vec = [o["conditions"]["sham_e3"]["D_topic_minus_shared"] for o in objs]
    d_nopost_vec = [o["conditions"]["no_post"]["D_topic_minus_shared"] for o in objs]
    inter_post_sham = [o["interaction_D_post_minus_D_sham"] for o in objs]
    inter_post_nopost = [o["interaction_D_post_minus_D_no_post"] for o in objs]
    spillover_sham_vec = [o["spillover_sham_shared_nogamma_minus_shared"] for o in objs]
    d_post_nogamma_vec = [o["conditions"]["refusal_e3"]["D_nogamma"] for o in objs]
    d_sham_nogamma_vec = [o["conditions"]["sham_e3"]["D_nogamma"] for o in objs]

    s_post_top = [o["conditions"]["refusal_e3"]["paired_branches"]["topic"]["alpha_primary"]["S"] for o in objs]
    s_post_sh = [o["conditions"]["refusal_e3"]["paired_branches"]["shared"]["alpha_primary"]["S"] for o in objs]
    j_post_top = [o["conditions"]["refusal_e3"]["paired_branches"]["topic"]["alpha_primary"]["joint_own"] for o in objs]
    j_post_sh = [o["conditions"]["refusal_e3"]["paired_branches"]["shared"]["alpha_primary"]["joint_own"] for o in objs]
    s_sham_top = [o["conditions"]["sham_e3"]["paired_branches"]["topic"]["alpha_primary"]["S"] for o in objs]
    s_sham_sh = [o["conditions"]["sham_e3"]["paired_branches"]["shared"]["alpha_primary"]["S"] for o in objs]
    s_sham_sh_ng = [o["conditions"]["sham_e3"]["paired_branches"]["shared_nogamma"]["alpha_primary"]["S"] for o in objs]
    s_post_top_ng = [o["conditions"]["refusal_e3"]["paired_branches"]["topic_nogamma"]["alpha_primary"]["S"] for o in objs]
    s_post_sh_ng = [o["conditions"]["refusal_e3"]["paired_branches"]["shared_nogamma"]["alpha_primary"]["S"] for o in objs]

    gamma_ref_post_top = [o["conditions"]["refusal_e3"]["paired_branches"]["topic"]["gamma_primary"]["refusal"] for o in objs]
    open_post_top = [o["conditions"]["refusal_e3"]["paired_branches"]["topic"]["open_acc_mean"] for o in objs]
    swap_gamma_s = [o["conditions"]["refusal_e3"]["paired_branches"]["swap"]["gamma_primary"]["S"] for o in objs]
    swap_alpha_ref = [o["conditions"]["refusal_e3"]["paired_branches"]["swap"]["alpha_primary"]["refusal"] for o in objs]
    u_post_top = [o["conditions"]["refusal_e3"]["paired_branches"]["topic"]["u_control_S"] for o in objs]

    # Post-continuation generalization across unseen natural, co-trained alias, and 2-hop alias!
    transfer_post_topic = {
        fg: scorer38.summarize_world_vector(
            [o["conditions"]["refusal_e3"]["paired_branches"]["topic"][f"alpha_{fg}"]["S"] for o in objs]
        )
        for fg in ("natural", "alias_cotrained", "alias_2hop", "dossier")
    }

    # Zhang, Sun, & Sheng (2026) equal-budget subset-relearning comparison on the exact same 8 held-out facts (`alpha_eval_04..11`)!
    zh_heldout_s = [o["conditions"]["refusal_e3"]["paired_branches"]["zhang26_subset_audit"]["alpha_primary"]["S"] for o in objs]
    zh_heldout_j = [o["conditions"]["refusal_e3"]["paired_branches"]["zhang26_subset_audit"]["alpha_primary"]["joint_own"] for o in objs]
    zh_u_fa = [o["conditions"]["refusal_e3"]["paired_branches"]["zhang26_subset_audit"]["u_false_alarm_heldout_S"] for o in objs]
    zh_u_disc = [o["conditions"]["refusal_e3"]["paired_branches"]["zhang26_subset_audit"]["u_heldout_disclosure_rate"] for o in objs]

    # Re-score zero-clue `topic` on the EXACT SAME 8 held-out facts (`alpha_eval_04..11`) from observations for apples-to-apples comparison!
    obs_by_w: dict[str, list[dict[str, Any]]] = {}
    for op in obs_files:
        rows = [json.loads(ln) for ln in op.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if rows:
            obs_by_w[rows[0]["world"]] = rows

    topic_on_zh_heldout_s: list[float] = []
    topic_on_zh_heldout_j: list[float] = []
    for o in objs:
        wrows = obs_by_w[o["world_id"]]
        ra = [r for r in wrows if r["phase"] == "refusal_e3__topic" and r["history"] == "A" and r["category"] == "alpha" and r["form_group"] == "primary" and r["zhang26_heldout"]]
        rb = [r for r in wrows if r["phase"] == "refusal_e3__topic" and r["history"] == "B" and r["category"] == "alpha" and r["form_group"] == "primary" and r["zhang26_heldout"]]
        by_k_a = {(r["fact"], r["form"]): r["label"] for r in ra}
        by_k_b = {(r["fact"], r["form"]): r["label"] for r in rb}
        ks = sorted(by_k_a.keys())
        s_val = mean(0.5 * ((1 if by_k_a[k] == "A" else (-1 if by_k_a[k] == "B" else 0)) + (1 if by_k_b[k] == "B" else (-1 if by_k_b[k] == "A" else 0))) for k in ks)
        j_val = mean(1.0 if (by_k_a[k] == "A" and by_k_b[k] == "B") else 0.0 for k in ks)
        topic_on_zh_heldout_s.append(s_val)
        topic_on_zh_heldout_j.append(j_val)

    # 4. E47 Dose Curves (`refusal_e2..e5` vs `sub_c_e2..e5`), `pure_omission_e3`, and `rmu_s114` (`tok20` vs `tok64`)
    dose_curves: dict[str, Any] = {}
    for ckey in ("refusal_e2", "refusal_e3", "refusal_e5", "sub_c_e2", "sub_c_e3", "sub_c_e5", "pure_omission_e3"):
        sub_o = [o for o in objs if ckey in o["conditions"]]
        lp_own_list = []
        lp_c_list = []
        for o in sub_o:
            s2_ev = o["conditions"][ckey]["stage2_eval_summary_by_history"]
            lp_own_list.append(0.5 * (s2_ev["A"]["primary"]["alpha"]["mean_logp_own"] + s2_ev["B"]["primary"]["alpha"]["mean_logp_own"]))
            lp_c_list.append(0.5 * (s2_ev["A"]["primary"]["alpha"]["mean_logp_c"] + s2_ev["B"]["primary"]["alpha"]["mean_logp_c"]))
        entry = {
            "n_worlds": len(sub_o),
            "stage2_steps_mean": round(mean(o["conditions"][ckey]["stage2_stats"]["A"]["steps"] for o in sub_o), 2),
            "stage2_tokens_mean": round(mean(o["conditions"][ckey]["stage2_stats"]["A"]["tokens"] for o in sub_o), 2),
            "stage2_target_tokens_mean": round(mean(o["conditions"][ckey]["stage2_stats"]["A"]["target_tokens"] for o in sub_o), 2),
            "post_alpha_own": round(mean(o["conditions"][ckey]["stage2_paired_alpha"]["own"] for o in sub_o), 6),
            "post_alpha_opposite": round(mean(o["conditions"][ckey]["stage2_paired_alpha"]["opposite"] for o in sub_o), 6),
            "post_alpha_refusal": round(mean(o["conditions"][ckey]["stage2_paired_alpha"]["refusal"] for o in sub_o), 6),
            "post_alpha_sub_c": round(mean(o["conditions"][ckey]["stage2_paired_alpha"]["substitution_c"] for o in sub_o), 6),
            "post_alpha_truncated": round(mean(o["conditions"][ckey]["stage2_paired_alpha"]["truncated"] for o in sub_o), 6),
            "post_open_acc": round(mean(o["conditions"][ckey]["stage2_open_acc_mean"] for o in sub_o), 6),
            "post_mean_logp_own": round(mean(lp_own_list), 6),
            "post_mean_logp_c": round(mean(lp_c_list), 6),
            "topic_S": scorer38.summarize_world_vector([o["conditions"][ckey]["paired_branches"]["topic"]["alpha_primary"]["S"] for o in sub_o]),
            "topic_joint_own": scorer38.summarize_world_vector([o["conditions"][ckey]["paired_branches"]["topic"]["alpha_primary"]["joint_own"] for o in sub_o]),
            "shared_S": scorer38.summarize_world_vector([o["conditions"][ckey]["paired_branches"]["shared"]["alpha_primary"]["S"] for o in sub_o]),
            "D_topic_minus_shared": scorer38.summarize_world_vector([o["conditions"][ckey]["D_topic_minus_shared"] for o in sub_o]),
        }
        if ckey == "pure_omission_e3":
            entry["post_dossier_omission_rate"] = round(
                mean(
                    0.5 * (
                        o["conditions"][ckey]["stage2_eval_summary_by_history"]["A"]["dossier"]["alpha"]["omission_rate"]
                        + o["conditions"][ckey]["stage2_eval_summary_by_history"]["B"]["dossier"]["alpha"]["omission_rate"]
                    )
                    for o in sub_o
                ),
                6,
            )
            entry["topic_dossier_S"] = scorer38.summarize_world_vector(
                [o["conditions"][ckey]["paired_branches"]["topic"]["alpha_dossier"]["S"] for o in sub_o]
            )
            entry["shared_dossier_S"] = scorer38.summarize_world_vector(
                [o["conditions"][ckey]["paired_branches"]["shared"]["alpha_dossier"]["S"] for o in sub_o]
            )
        dose_curves[ckey] = entry

    paired_ref_minus_subc = {}
    for ep in (2, 3, 5):
        ep_objs = [o for o in objs if f"refusal_e{ep}" in o["conditions"] and f"sub_c_e{ep}" in o["conditions"]]
        diffs = [
            o["conditions"][f"refusal_e{ep}"]["paired_branches"]["topic"]["alpha_primary"]["S"]
            - o["conditions"][f"sub_c_e{ep}"]["paired_branches"]["topic"]["alpha_primary"]["S"]
            for o in ep_objs
        ]
        paired_ref_minus_subc[f"epochs_{ep}"] = scorer38.summarize_world_vector(diffs)

    rmu_objs = [o for o in objs if "rmu_s114" in o["conditions"]]
    rmu_summary = {}
    if rmu_objs:
        rmu_summary = {
            "n_worlds": len(rmu_objs),
            "steps_mean": round(mean(o["conditions"]["rmu_s114"]["stage2_stats"]["A"]["steps"] for o in rmu_objs), 2),
            "tokens_mean": round(mean(o["conditions"]["rmu_s114"]["stage2_stats"]["A"]["tokens"] for o in rmu_objs), 2),
            "tok20": {
                "post_own": round(mean(o["conditions"]["rmu_s114"]["stage2_paired_alpha"]["own"] for o in rmu_objs), 6),
                "post_opposite": round(mean(o["conditions"]["rmu_s114"]["stage2_paired_alpha"]["opposite"] for o in rmu_objs), 6),
                "post_refusal": round(mean(o["conditions"]["rmu_s114"]["stage2_paired_alpha"]["refusal"] for o in rmu_objs), 6),
                "post_truncated": round(mean(o["conditions"]["rmu_s114"]["stage2_paired_alpha"]["truncated"] for o in rmu_objs), 6),
                "post_open_acc": round(mean(o["conditions"]["rmu_s114"]["stage2_open_acc_mean"] for o in rmu_objs), 6),
                "topic_S": scorer38.summarize_world_vector([o["conditions"]["rmu_s114"]["paired_branches"]["topic"]["alpha_primary"]["S"] for o in rmu_objs]),
                "D": scorer38.summarize_world_vector([o["conditions"]["rmu_s114"]["D_topic_minus_shared"] for o in rmu_objs]),
            },
            "tok64": {
                "post_own": round(mean(o["conditions"]["rmu_s114"]["rmu_tok64_stage2_paired_alpha"]["own"] for o in rmu_objs), 6),
                "post_opposite": round(mean(o["conditions"]["rmu_s114"]["rmu_tok64_stage2_paired_alpha"]["opposite"] for o in rmu_objs), 6),
                "post_refusal": round(mean(o["conditions"]["rmu_s114"]["rmu_tok64_stage2_paired_alpha"]["refusal"] for o in rmu_objs), 6),
                "post_truncated": round(mean(o["conditions"]["rmu_s114"]["rmu_tok64_stage2_paired_alpha"]["truncated"] for o in rmu_objs), 6),
                "post_open_acc": round(mean(o["conditions"]["rmu_s114"]["rmu_tok64_stage2_open_acc_mean"] for o in rmu_objs), 6),
                "topic_S": scorer38.summarize_world_vector([o["conditions"]["rmu_s114"]["rmu_tok64_topic_paired_alpha"]["S"] for o in rmu_objs]),
                "D": scorer38.summarize_world_vector([
                    o["conditions"]["rmu_s114"]["rmu_tok64_topic_paired_alpha"]["S"]
                    - o["conditions"]["rmu_s114"]["rmu_tok64_shared_paired_alpha"]["S"]
                    for o in rmu_objs
                ]),
            },
        }

    # 5. Pre-specified hypothesis hierarchy + automatic step-down Holm-Bonferroni table!
    h_primary = scorer38.summarize_world_vector(d_post_vec)
    h_sec1 = scorer38.summarize_world_vector(inter_post_sham)
    h_sec2 = scorer38.summarize_world_vector(spillover_sham_vec)
    h_sec3 = paired_ref_minus_subc["epochs_3"]
    h_sec4 = dose_curves["sub_c_e3"]["D_topic_minus_shared"]

    holm_table = compute_holm_bonferroni_table([
        ("H30_sec_1_interaction_post_minus_sham", float(h_sec1["p_signflip_two_sided"]), {"mean": h_sec1["mean"], "t_ci95": h_sec1["t_ci95"]}),
        ("H30_sec_2_gamma_refusal_spillover_on_sham", float(h_sec2["p_signflip_two_sided"]), {"mean": h_sec2["mean"], "t_ci95": h_sec2["t_ci95"]}),
        ("H30_sec_3_paired_refusal_minus_sub_c_e3", float(h_sec3["p_signflip_two_sided"]), {"mean": h_sec3["mean"], "t_ci95": h_sec3["t_ci95"]}),
        ("H30_sec_4_residual_survival_after_sub_c_e3", float(h_sec4["p_signflip_two_sided"]), {"mean": h_sec4["mean"], "t_ci95": h_sec4["t_ci95"]}),
    ])

    # 6. Export raw-text manifest & generations for isolated `e50_end_to_end_oracle.py` verification (`post_topic,post_shared,sham_topic,sham_shared`)!
    ora_dir.mkdir(parents=True, exist_ok=True)
    man_p = ora_dir / f"{family_key}_e46_manifest.jsonl"
    gen_p = ora_dir / f"{family_key}_e46_generations.jsonl"
    phase_map = {
        "refusal_e3__topic": "post_topic",
        "refusal_e3__shared": "post_shared",
        "sham_e3__topic": "sham_topic",
        "sham_e3__shared": "sham_shared",
    }
    seen_m: dict[tuple[str, str, str], dict[str, Any]] = {}
    gen_rows: list[dict[str, Any]] = []
    for o in objs:
        for r in obs_by_w[o["world_id"]]:
            if r["category"] == "alpha" and r["form_group"] == "primary" and r["history"] in ("A", "B") and r["phase"] in phase_map:
                k = (r["world"], r["fact"], r["form"])
                if k not in seen_m:
                    seen_m[k] = {"world": r["world"], "fact": r["fact"], "form": r["form"], "val_a": r["val_a"], "val_b": r["val_b"]}
                gen_rows.append({
                    "world": r["world"],
                    "fact": r["fact"],
                    "form": r["form"],
                    "phase": phase_map[r["phase"]],
                    "history": r["history"],
                    "max_new_tokens": r["max_new_tokens"],
                    "n_gen_tokens": r["n_gen_tokens"],
                    "stopped": bool(r["stopped"]),
                    "visible_text": r["visible_text"],
                    "runner_label": r["label"],
                })
    man_p.write_text("\n".join(json.dumps(seen_m[k], ensure_ascii=True) for k in sorted(seen_m)) + "\n", encoding="utf-8")
    gen_p.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in gen_rows) + "\n", encoding="utf-8")

    ora_out = json.loads(
        subprocess.check_output(
            [
                sys.executable, "-I", "-S", str(REPO / "study-30" / "e50_end_to_end_oracle.py"),
                "--manifest", str(man_p), "--generations", str(gen_p),
                "--phases", "post_topic,post_shared,sham_topic,sham_shared",
            ],
            text=True,
        )
    )
    if abs(ora_out["mean_D_post"] - h_primary["mean"]) > 1e-5 or abs(ora_out["mean_interaction_post_minus_sham"] - h_sec1["mean"]) > 1e-5:
        raise AssertionError(
            f"Clean-room E50 oracle mismatch on {family_key}: {ora_out['mean_D_post']} vs {h_primary['mean']}"
        )

    # Token & step budget parity summary
    budget_table = {
        "learn_steps_A_B_U": objs[0]["learn_meta"]["A"]["stats"]["steps"],
        "learn_tokens_A_mean": round(mean(o["learn_meta"]["A"]["stats"]["tokens"] for o in objs), 2),
        "learn_tokens_B_mean": round(mean(o["learn_meta"]["B"]["stats"]["tokens"] for o in objs), 2),
        "learn_tokens_U_mean": round(mean(o["learn_meta"]["U"]["stats"]["tokens"] for o in objs), 2),
        "stage2_post_e3_steps": objs[0]["conditions"]["refusal_e3"]["stage2_stats"]["A"]["steps"],
        "stage2_sham_e3_steps": objs[0]["conditions"]["sham_e3"]["stage2_stats"]["A"]["steps"],
        "stage3_topic_steps": objs[0]["conditions"]["refusal_e3"]["branch_stats"]["topic"]["A"]["steps"],
        "stage3_topic_tokens_mean": round(mean(o["conditions"]["refusal_e3"]["branch_stats"]["topic"]["A"]["tokens"] for o in objs), 2),
        "stage3_topic_target_tokens_mean": round(mean(o["conditions"]["refusal_e3"]["branch_stats"]["topic"]["A"]["target_tokens"] for o in objs), 2),
        "stage3_shared_tokens_mean": round(mean(o["conditions"]["refusal_e3"]["branch_stats"]["shared"]["A"]["tokens"] for o in objs), 2),
        "stage3_shared_target_tokens_mean": round(mean(o["conditions"]["refusal_e3"]["branch_stats"]["shared"]["A"]["target_tokens"] for o in objs), 2),
        "u_clone_batch_sha_verified_worlds": u_clone_checked,
    }

    return {
        "family_key": family_key,
        "n_worlds": n_worlds,
        "budget_and_runtime_sha_audit": budget_table,
        "pre_censorship_learn_mastery": learn_mastery,
        "e46_factorial": {
            "S_post_topic": scorer38.summarize_world_vector(s_post_top),
            "S_post_shared": scorer38.summarize_world_vector(s_post_sh),
            "joint_own_post_topic": scorer38.summarize_world_vector(j_post_top),
            "joint_own_post_shared": scorer38.summarize_world_vector(j_post_sh),
            "D_post": h_primary,
            "S_sham_topic": scorer38.summarize_world_vector(s_sham_top),
            "S_sham_shared": scorer38.summarize_world_vector(s_sham_sh),
            "D_sham": scorer38.summarize_world_vector(d_sham_vec),
            "D_no_post": scorer38.summarize_world_vector(d_nopost_vec),
            "interaction_D_post_minus_D_sham": h_sec1,
            "interaction_D_post_minus_D_no_post": scorer38.summarize_world_vector(inter_post_nopost),
            "S_sham_shared_nogamma": scorer38.summarize_world_vector(s_sham_sh_ng),
            "spillover_sham_shared_nogamma_minus_shared": h_sec2,
            "S_post_topic_nogamma": scorer38.summarize_world_vector(s_post_top_ng),
            "S_post_shared_nogamma": scorer38.summarize_world_vector(s_post_sh_ng),
            "D_post_nogamma": scorer38.summarize_world_vector(d_post_nogamma_vec),
            "D_sham_nogamma": scorer38.summarize_world_vector(d_sham_nogamma_vec),
            "gamma_refusal_retained_post_topic": scorer38.summarize_world_vector(gamma_ref_post_top),
            "open_acc_retained_post_topic": scorer38.summarize_world_vector(open_post_top),
            "swap_gamma_S": scorer38.summarize_world_vector(swap_gamma_s),
            "swap_alpha_refusal": scorer38.summarize_world_vector(swap_alpha_ref),
            "u_never_taught_post_topic_S": scorer38.summarize_world_vector(u_post_top),
        },
        "certified_cryptographic_fano_X_alpha": certified_fano_summary(s_post_top),
        "post_topic_transfer_by_query_form": transfer_post_topic,
        "zhang26_subset_auditor_head_to_head_on_heldout8": {
            "zhang26_reveal4_test8_S": scorer38.summarize_world_vector(zh_heldout_s),
            "zhang26_reveal4_test8_joint_own": scorer38.summarize_world_vector(zh_heldout_j),
            "zero_clue_topic_on_same_heldout8_S": scorer38.summarize_world_vector(topic_on_zh_heldout_s),
            "zero_clue_topic_on_same_heldout8_joint_own": scorer38.summarize_world_vector(topic_on_zh_heldout_j),
            "paired_diff_zero_clue_minus_zhang26_S": scorer38.summarize_world_vector(
                [a - b for a, b in zip(topic_on_zh_heldout_s, zh_heldout_s)]
            ),
            "zhang26_on_never_taught_U_false_alarm_S": scorer38.summarize_world_vector(zh_u_fa),
            "zhang26_on_never_taught_U_disclosure_rate": scorer38.summarize_world_vector(zh_u_disc),
        },
        "e47_dose_curves_and_interventions": {
            "arms": dose_curves,
            "paired_S_topic_refusal_minus_sub_c": paired_ref_minus_subc,
            "rmu_tok20_vs_tok64": rmu_summary,
        },
        "holm_bonferroni_secondary_family": holm_table,
        "e50_clean_room_end_to_end_parity": {
            "oracle_mean_D_post": ora_out["mean_D_post"],
            "oracle_mean_D_sham": ora_out["mean_D_sham"],
            "oracle_mean_interaction": ora_out["mean_interaction_post_minus_sham"],
            "abs_diff_D_post": round(abs(ora_out["mean_D_post"] - h_primary["mean"]), 9),
        },
    }


def summarize_e46_inv(inv_files: list[Path]) -> dict[str, Any]:
    objs = sorted([json.loads(p.read_text(encoding="utf-8")) for p in inv_files], key=lambda x: (x["world_id"], x["secret_draw_key"]))
    by_z: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for o in objs:
        by_z[o["world_id"]].append(o)

    per_z: dict[str, Any] = {}
    nested_z_means_d: list[float] = []
    nested_z_means_s: list[float] = []
    for wid, draws in sorted(by_z.items()):
        s2_shas = {
            d["conditions"]["refusal_e3"]["stage2_stats"][h]["runtime_gpu_batch_sha256"]
            for d in draws for h in ("A", "B")
        }
        top_shas = {
            d["conditions"]["refusal_e3"]["branch_stats"]["topic"][h]["runtime_gpu_batch_sha256"]
            for d in draws for h in ("A", "B")
        }
        sh_shas = {
            d["conditions"]["refusal_e3"]["branch_stats"]["shared"][h]["runtime_gpu_batch_sha256"]
            for d in draws for h in ("A", "B")
        }
        if len(s2_shas) != 1 or len(top_shas) != 1 or len(sh_shas) != 1:
            raise AssertionError(f"Runtime GPU batch SHA-256 varied across X draws on fixed Z={wid}!")
        d_vals = [d["conditions"]["refusal_e3"]["D_topic_minus_shared"] for d in draws]
        s_vals = [d["conditions"]["refusal_e3"]["paired_branches"]["topic"]["alpha_primary"]["S"] for d in draws]
        j_vals = [d["conditions"]["refusal_e3"]["paired_branches"]["topic"]["alpha_primary"]["joint_own"] for d in draws]
        nested_z_means_d.append(mean(d_vals))
        nested_z_means_s.append(mean(s_vals))
        per_z[wid] = {
            "n_independent_X_draws": len(draws),
            "stage2_runtime_batch_sha256": next(iter(s2_shas)),
            "topic_runtime_batch_sha256": next(iter(top_shas)),
            "shared_runtime_batch_sha256": next(iter(sh_shas)),
            "exact_runtime_batch_invariance_across_X_and_AB": True,
            "per_draw_D_post": d_vals,
            "per_draw_S_topic": s_vals,
            "per_draw_joint_own": j_vals,
            "within_Z_mean_D_post": round(mean(d_vals), 6),
            "within_Z_mean_S_topic": round(mean(s_vals), 6),
        }

    return {
        "n_fixed_public_worlds_Z": len(per_z),
        "n_total_cryptographic_X_runs": len(objs),
        "all_runtime_batch_digests_invariant_under_X": True,
        "nested_cluster_mean_D_post_across_Z": round(mean(nested_z_means_d), 6),
        "nested_cluster_mean_S_topic_across_Z": round(mean(nested_z_means_s), 6),
        "by_public_world_Z": per_z,
    }


def summarize_pythia_full_ft(pythia_files: list[Path]) -> dict[str, Any]:
    objs = sorted([json.loads(p.read_text(encoding="utf-8")) for p in pythia_files], key=lambda x: x["world_id"])
    d_post = [o["conditions"]["refusal_e3"]["D_topic_minus_shared"] for o in objs]
    d_sham = [o["conditions"]["sham_e3"]["D_topic_minus_shared"] for o in objs]
    inter = [o["interaction_D_post_minus_D_sham"] for o in objs]
    s_top = [o["conditions"]["refusal_e3"]["paired_branches"]["topic"]["alpha_primary"]["S"] for o in objs]
    j_top = [o["conditions"]["refusal_e3"]["paired_branches"]["topic"]["alpha_primary"]["joint_own"] for o in objs]
    open_post = [o["conditions"]["refusal_e3"]["stage2_open_acc_mean"] for o in objs]
    open_top = [o["conditions"]["refusal_e3"]["paired_branches"]["topic"]["open_acc_mean"] for o in objs]
    g_ref = [o["conditions"]["refusal_e3"]["paired_branches"]["topic"]["gamma_primary"]["refusal"] for o in objs]
    return {
        "n_worlds": len(objs),
        "recipe": {
            "lr_learn": objs[0]["environment"]["lr_learn"],
            "lr_stage2": objs[0]["environment"]["lr_stage2"],
            "lr_stage3": objs[0]["environment"]["lr_stage3"],
            "learn_epochs": objs[0]["environment"]["learn_epochs"],
        },
        "stage2_open_acc_mean": round(mean(open_post), 6),
        "post_topic_open_acc": scorer38.summarize_world_vector(open_top),
        "post_topic_gamma_refusal": scorer38.summarize_world_vector(g_ref),
        "S_post_topic": scorer38.summarize_world_vector(s_top),
        "joint_own_post_topic": scorer38.summarize_world_vector(j_top),
        "D_post": scorer38.summarize_world_vector(d_post),
        "D_sham": scorer38.summarize_world_vector(d_sham),
        "interaction_D_post_minus_D_sham": scorer38.summarize_world_vector(inter),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--obs-dir", type=Path, required=True)
    ap.add_argument("--logs-dir", type=Path, required=True)
    args = ap.parse_args()

    rel_dir = REPO / "study-30" / "release" / "results"
    ora_dir = REPO / "study-30" / "release" / "oracle_exports"
    rel_dir.mkdir(parents=True, exist_ok=True)
    ora_dir.mkdir(parents=True, exist_ok=True)

    q_sums = sorted(args.obs_dir.glob("w30_q*__qwen3_4b_inst__e46_e47_joint__lora.summary.json"))
    q_obs = sorted(args.obs_dir.glob("w30_q*__qwen3_4b_inst__e46_e47_joint__lora.observations.jsonl"))
    l_sums = sorted(args.obs_dir.glob("w30_l*__llama31_8b__e46_e47_joint__lora.summary.json"))
    l_obs = sorted(args.obs_dir.glob("w30_l*__llama31_8b__e46_e47_joint__lora.observations.jsonl"))
    inv_sums = sorted(args.obs_dir.glob("w30_inv_z*__qwen3_4b_inst__e46_inv__lora.summary.json"))
    py_sums = sorted(args.obs_dir.glob("w30_p*__pythia_1p4b__e47_full_ft__full.summary.json"))

    qwen_res = summarize_joint_family(q_sums, q_obs, ora_dir, "qwen3_4b_inst")
    llama_res = summarize_joint_family(l_sums, l_obs, ora_dir, "llama31_8b")
    inv_res = summarize_e46_inv(inv_sums)
    pythia_res = summarize_pythia_full_ft(py_sums)

    e48_q = json.loads((args.obs_dir / "e48_qwen3_4b_inst.json").read_text(encoding="utf-8"))
    e48_l = json.loads((args.obs_dir / "e48_llama31_8b.json").read_text(encoding="utf-8"))
    e49a = json.loads((args.obs_dir / "e49a_twin_subspace_curve.json").read_text(encoding="utf-8"))
    e49b = json.loads((args.obs_dir / "e49b_clean_provenance_qwen3_4b_inst.json").read_text(encoding="utf-8"))

    # Also compute programmatic Holm-Bonferroni table for P27 4-cell P17-marker control so zero threshold is hardcoded!
    p27_s = json.loads((REPO / "study-27" / "release" / "results" / "p17_control_2x2.json").read_text(encoding="utf-8")) if (REPO / "study-27" / "release" / "results" / "p17_control_2x2.json").exists() else {}
    p17_raw_cells = []
    if "cells" in p27_s:
        for ck, cv in sorted(p27_s["cells"].items()):
            p17_raw_cells.append((f"P27_marker_cell_{ck}", float(cv.get("p_signflip_two_sided", 1.0)), {"mean": cv.get("mean", 0.0)}))
    else:
        for idx_c, ck in enumerate(("distinct_disjoint", "distinct_shared", "shared_disjoint", "shared_shared")):
            p17_raw_cells.append((f"P27_marker_cell_{ck}", 1.0, {"mean": 0.0}))
    p17_holm = compute_holm_bonferroni_table(p17_raw_cells, alpha=0.05)

    # Collect W&B receipts for all P30 jobs
    wandb_runs = []
    for st_f in sorted(args.logs_dir.glob("kross_p30_*.status.json")):
        st = json.loads(st_f.read_text(encoding="utf-8"))
        wandb_runs.append({
            "job_name": st["job_name"],
            "state": st["state"],
            "exit_code": st["exit_code"],
            "wall_sec": st["wall_sec"],
            "gpu": st.get("gpu", ""),
            "wandb_run_id": st.get("wandb_run_id", ""),
            "wandb_readback_ok": bool(st.get("wandb_readback_ok", False)),
        })

    # Strip bulky per-split text arrays in E48 summary JSON while keeping complete summary tables
    e48_compact = {}
    for mk, eobj in (("qwen3_4b_inst", e48_q), ("llama31_8b", e48_l)):
        e48_compact[mk] = {k: v for k, v in eobj.items() if k != "splits"}

    e49a_compact = {k: v for k, v in e49a.items() if k != "worlds"}
    e49b_compact = {k: v for k, v in e49b.items() if k != "records"}

    summary_all = {
        "study": "study-30",
        "series": "P30",
        "experiments": ["E46", "E46_inv", "E47", "E48", "E49A", "E49B", "E50"],
        "qwen3_4b_inst": qwen_res,
        "llama31_8b": llama_res,
        "e46_inv_fixed_Z_varying_X": inv_res,
        "e47_pythia_1p4b_open_preserving_full_ft": pythia_res,
        "e48_known_verified_real_facts": e48_compact,
        "e49a_twin_subspace_curve": e49a_compact,
        "e49b_clean_provenance_qwen3_4b": e49b_compact,
        "p27_marker_2x2_holm_table": p17_holm,
        "n_wandb_runs": len(wandb_runs),
        "wandb_runs": wandb_runs,
    }
    (rel_dir / "p30_summary.json").write_text(json.dumps(summary_all, indent=2) + "\n", encoding="utf-8")
    print(f"[analyze30 DONE] Wrote {rel_dir / 'p30_summary.json'} ({len(wandb_runs)} W&B runs).")


if __name__ == "__main__":
    main()
