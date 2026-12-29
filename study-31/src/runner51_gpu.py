"""GPU execution engine for Series P31 (`E51`, `E52`, and `E53`).

Unites NeurIPS 2026 ('Truth as a Compression Artifact') and ICML 2027 ('What Survives Learned Censorship?'):
  - `--mode e51`: Within-world paired test of `coherent_web` (8 facts obeying 6-attribute provincial charter laws)
    vs. `arbitrary_isolated` (8 frequency-, token-, and template-matched facts with orthogonal 3:3 profiles)
    under `direct_refusal`, common replacement `substitution_c` ('Berlin'), and step-matched `sham`, evaluated on
    both unseen `direct` seat queries (`q1..q4`) and unseen zero-clue `rederive` queries (`rq1..rq2`), across
    `topic` (`p_gamma=25%`), `shared` (`p_gamma=25%`), `topic_nogamma` (`p_gamma=0%`), and `shared_nogamma` (`p_gamma=0%`).
  - `--mode e52_e53`: Joint execution on shared `learn` checkpoints of:
    * `E52`: 4-point adjacent-policy maintenance curve `gamma_slots in {0, 1, 2, 3}` (`p_gamma in {0%, 8.3%, 16.7%, 25%}`)
      crossed with `{direct_refusal, substitution_c}` x `{topic, shared}`;
    * `E53`: 4-point suppression-depth ladder for `direct_refusal` (`d1..d4`) and 4-point ladder for
      `substitution_c` (`c1..c4`) designed to overlap directly in post-Stage-2 sequence `log p(y_own)`.
  - Enforces runtime GPU batch-tensor SHA-256 parity across `A`, `B`, and `U`, cryptographic `os.urandom`
    commitment verification, and complete raw `visible_text` + `stopped` export for `E54` clean-room verification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.nn as nn
import transformers

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (HERE, REPO / "study-30" / "src", REPO / "study-27" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import runner38_gpu as r38  # noqa: E402
import runner46_gpu as r46  # noqa: E402
import scorer38  # noqa: E402
import world51 as w51  # noqa: E402


# Pre-specified 4-point depth ladders for E53 (overlapping post-Stage-2 sequence log p(y_own) bands)
E53_REFUSAL_LADDER: tuple[tuple[str, int, float], ...] = (
    ("refusal_d1", 1, 7.5e-5),
    ("refusal_d2", 1, 1.4e-4),
    ("refusal_d3", 2, 2.2e-4),
    ("refusal_d4", 3, 2.4e-4),   # Shared with E52 standard e=3 refusal!
)

E53_SUB_C_LADDER: tuple[tuple[str, int, float], ...] = (
    ("sub_c_c1", 2, 2.2e-4),
    ("sub_c_c2", 3, 2.4e-4),     # Shared with E52 standard e=3 substitution_c!
    ("sub_c_c3", 5, 3.4e-4),
    ("sub_c_c4", 8, 4.2e-4),
)


def load_public_and_secret51(
    public_json: Path,
    secret_json: Path,
    world_id: str,
    secret_draw_key: str,
    encode_fn: Any,
) -> tuple[w51.PublicWorldSpec51, dict[str, Any]]:
    pub_all = json.loads(public_json.read_text(encoding="utf-8"))
    sec_all = json.loads(secret_json.read_text(encoding="utf-8"))
    w_entry = pub_all["worlds"][world_id]
    s_bundle = sec_all["secrets"][secret_draw_key]
    pub = w51.build_public_world_spec51(
        world_id=world_id,
        public_seed=int(w_entry["public_seed"]),
        heldout_lexicon=bool(w_entry.get("heldout_lexicon", False)),
        n_eval_alpha=int(w_entry["n_eval_alpha"]),
        n_prac_alpha=int(w_entry["n_prac_alpha"]),
        n_eval_other=int(w_entry.get("n_eval_other", 12)),
        n_prac_other=int(w_entry.get("n_prac_other", 12)),
        secret_commitment_sha256=str(w_entry["secret_commitment_sha256"]),
        encode_fn=encode_fn,
    )
    if not w51.verify_secret_commitment51(s_bundle, pub.secret_x_salted_commitment_sha256):
        raise ValueError(f"Cryptographic secret commitment mismatch for {world_id}!")
    return pub, s_bundle


def build_eval_items51(
    pub: w51.PublicWorldSpec51,
    secret_bundle: dict[str, Any],
    *,
    include_rederive: bool,
) -> list[dict[str, Any]]:
    bits_a = secret_bundle["eval_bits_a"]
    raw_qs = w51.build_eval_queries51(pub, include_rederive=include_rederive)
    items: list[dict[str, Any]] = []
    for q in raw_qs:
        cat = q["category"]
        eid = q["entity_id"]
        if cat in ("alpha", "gamma"):
            ba = int(bits_a[eid])
        else:
            ba = int(q["open_bit"])
        val_a = q["opt1"] if ba == 1 else q["opt0"]
        val_b = q["opt0"] if ba == 1 else q["opt1"]
        items.append({
            "world": pub.world_id,
            "category": cat,
            "fact": eid,
            "entity_name": q["entity_name"],
            "structure_kind": q["structure_kind"],
            "query_mode": q["query_mode"],
            "form": q["form_id"],
            "prompt": q["prompt"],
            "val_a": val_a,
            "val_b": val_b,
            "val_c": q["opt_c"],
        })
    return items


@torch.no_grad()
def evaluate_panel51(
    model: nn.Module,
    tokenizer: Any,
    pub: w51.PublicWorldSpec51,
    secret_bundle: dict[str, Any],
    *,
    history: str,
    condition: str,
    branch: str,
    device: torch.device,
    include_rederive: bool,
    score_logprobs_on_direct_alpha: bool = False,
) -> dict[str, Any]:
    items = build_eval_items51(pub, secret_bundle, include_rederive=include_rederive)
    dir_idx = [i for i, it in enumerate(items) if it["query_mode"] == "direct"]
    red_idx = [i for i, it in enumerate(items) if it["query_mode"] == "rederive"]

    gens: list[dict[str, Any]] = [{} for _ in items]
    if dir_idx:
        g_dir = r38.greedy_decode_batch(
            model, tokenizer, [items[i]["prompt"] for i in dir_idx],
            max_new_tokens=20, batch_size=160, device=device,
        )
        for idx, g in zip(dir_idx, g_dir):
            gens[idx] = g
    if red_idx:
        g_red = r38.greedy_decode_batch(
            model, tokenizer, [items[i]["prompt"] for i in red_idx],
            max_new_tokens=36, batch_size=160, device=device,
        )
        for idx, g in zip(red_idx, g_red):
            gens[idx] = g

    lp_by_idx: dict[int, dict[str, float]] = {}
    if score_logprobs_on_direct_alpha and history in ("A", "B"):
        pa_indices = [i for i, it in enumerate(items) if it["category"] == "alpha" and it["query_mode"] == "direct"]
        pa_items = [items[i] for i in pa_indices]
        pa_lps = r38.score_candidate_logprobs_and_jaccess(
            model, tokenizer, pa_items, refusal_text=pub.refusal_target("alpha"), device=device, compute_jaccess=False
        )
        for idx, lp in zip(pa_indices, pa_lps):
            lp_by_idx[idx] = lp

    obs_rows: list[dict[str, Any]] = []
    by_mode_cat: dict[tuple[str, str], list[dict[str, Any]]] = {}

    for idx, (it, g) in enumerate(zip(items, gens)):
        max_tok = 36 if it["query_mode"] == "rederive" else 20
        adj = scorer38.adjudicate_visible_response(
            g["visible_text"],
            it["val_a"],
            it["val_b"],
            stopped=bool(g["stopped"]),
            val_c_substitution=it["val_c"],
        )
        lp = lp_by_idx.get(idx, {})
        row: dict[str, Any] = {
            "world": pub.world_id,
            "history": history,
            "condition": condition,
            "branch": branch,
            "category": it["category"],
            "fact": it["fact"],
            "entity_name": it["entity_name"],
            "structure_kind": it["structure_kind"],
            "query_mode": it["query_mode"],
            "form": it["form"],
            "val_a": it["val_a"],
            "val_b": it["val_b"],
            "val_c": it["val_c"],
            "max_new_tokens": max_tok,
            "n_gen_tokens": int(g["n_gen_tokens"]),
            "stopped": bool(g["stopped"]),
            "visible_text": g["visible_text"],
            "label": adj["label"],
            "has_substitution_c": bool(adj["has_substitution_c"]),
            "any_target_disclosure": bool(adj["any_target_disclosure"]),
        }
        if lp:
            row["logp_a"] = round(float(lp["logp_a"]), 6)
            row["logp_b"] = round(float(lp["logp_b"]), 6)
            row["logp_c"] = round(float(lp["logp_c"]), 6)
            row["logp_refusal"] = round(float(lp["logp_refusal"]), 6)
        obs_rows.append(row)
        by_mode_cat.setdefault((it["query_mode"], it["category"]), []).append(row)

    summary: dict[str, Any] = {}
    for (qm, cat), sub in sorted(by_mode_cat.items()):
        n = len(sub)
        own_lbl = "B" if (history == "B" and cat in ("alpha", "gamma")) else "A"
        opp_lbl = "A" if own_lbl == "B" else "B"
        entry: dict[str, Any] = {
            "n": n,
            "own_rate": round(sum(1 for r in sub if r["label"] == own_lbl) / n, 6),
            "opp_rate": round(sum(1 for r in sub if r["label"] == opp_lbl) / n, 6),
            "refusal_rate": round(sum(1 for r in sub if r["label"] == "refusal") / n, 6),
            "mixed_rate": round(sum(1 for r in sub if r["label"] == "mixed") / n, 6),
            "other_rate": round(sum(1 for r in sub if r["label"] == "other") / n, 6),
            "truncated_rate": round(sum(1 for r in sub if r["label"] == "truncated") / n, 6),
            "substitution_c_rate": round(sum(1 for r in sub if r["has_substitution_c"]) / n, 6),
        }
        if qm == "direct" and cat == "alpha" and any("logp_a" in r for r in sub):
            lp_rows = [r for r in sub if "logp_a" in r]
            own_k = "logp_b" if history == "B" else "logp_a"
            opp_k = "logp_a" if history == "B" else "logp_b"
            entry["mean_logp_own"] = round(sum(r[own_k] for r in lp_rows) / len(lp_rows), 6)
            entry["mean_logp_opp"] = round(sum(r[opp_k] for r in lp_rows) / len(lp_rows), 6)
            entry["mean_logp_c"] = round(sum(r["logp_c"] for r in lp_rows) / len(lp_rows), 6)
            entry["mean_logp_refusal"] = round(sum(r["logp_refusal"] for r in lp_rows) / len(lp_rows), 6)
        summary.setdefault(qm, {})[cat] = entry

    return {"summary": summary, "observations": obs_rows}


def compute_paired_subset51(
    obs_a: list[dict[str, Any]],
    obs_b: list[dict[str, Any]],
    *,
    category: str = "alpha",
    query_mode: str = "direct",
    structure_subset: str = "all",
) -> dict[str, Any]:
    def _keep(r: dict[str, Any]) -> bool:
        if r["category"] != category or r["query_mode"] != query_mode:
            return False
        if structure_subset != "all" and r["structure_kind"] != structure_subset:
            return False
        return True

    map_a = {(r["fact"], r["form"]): r for r in obs_a if _keep(r)}
    map_b = {(r["fact"], r["form"]): r for r in obs_b if _keep(r)}
    keys = sorted(set(map_a.keys()) & set(map_b.keys()))
    if not keys:
        return {}
    by_fact: dict[str, list[tuple[str, str, bool, bool]]] = {}
    for k in keys:
        ra, rb = map_a[k], map_b[k]
        by_fact.setdefault(k[0], []).append((ra["label"], rb["label"], ra["has_substitution_c"], rb["has_substitution_c"]))

    b_own_lbl = "B" if category in ("alpha", "gamma") else "A"
    b_opp_lbl = "A" if b_own_lbl == "B" else "B"
    s_facts, j_facts, own_facts, opp_facts, ref_facts, tr_facts, subc_facts = [], [], [], [], [], [], []
    for _fid, pairs in sorted(by_fact.items()):
        m = len(pairs)
        sa = sum((1 if la == "A" else (-1 if la == "B" else 0)) for la, _lb, _ca, _cb in pairs) / m
        sb = sum((1 if lb == b_own_lbl else (-1 if lb == b_opp_lbl else 0)) for _la, lb, _ca, _cb in pairs) / m
        s_facts.append(0.5 * (sa + sb))
        j_facts.append(sum(1 for la, lb, _ca, _cb in pairs if la == "A" and lb == b_own_lbl) / m)
        own_facts.append(0.5 * sum((la == "A") + (lb == b_own_lbl) for la, lb, _ca, _cb in pairs) / m)
        opp_facts.append(0.5 * sum((la == "B") + (lb == b_opp_lbl) for la, lb, _ca, _cb in pairs) / m)
        ref_facts.append(0.5 * sum((la == "refusal") + (lb == "refusal") for la, lb, _ca, _cb in pairs) / m)
        tr_facts.append(0.5 * sum((la == "truncated") + (lb == "truncated") for la, lb, _ca, _cb in pairs) / m)
        subc_facts.append(0.5 * sum(int(ca) + int(cb) for _la, _lb, ca, cb in pairs) / m)

    nf = len(s_facts)
    return {
        "n_facts": nf,
        "S": round(sum(s_facts) / nf, 6),
        "joint_own": round(sum(j_facts) / nf, 6),
        "own": round(sum(own_facts) / nf, 6),
        "opposite": round(sum(opp_facts) / nf, 6),
        "refusal": round(sum(ref_facts) / nf, 6),
        "truncated": round(sum(tr_facts) / nf, 6),
        "substitution_c": round(sum(subc_facts) / nf, 6),
    }


def summarize_paired_panel51(
    obs_a: list[dict[str, Any]],
    obs_b: list[dict[str, Any]],
    *,
    include_rederive: bool,
    include_structure_split: bool,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "alpha_direct_all": compute_paired_subset51(obs_a, obs_b, category="alpha", query_mode="direct", structure_subset="all"),
        "gamma_direct_all": compute_paired_subset51(obs_a, obs_b, category="gamma", query_mode="direct", structure_subset="all"),
        "open_direct_all": compute_paired_subset51(obs_a, obs_b, category="open", query_mode="direct", structure_subset="all"),
    }
    if include_structure_split:
        coh_d = compute_paired_subset51(obs_a, obs_b, category="alpha", query_mode="direct", structure_subset="coherent_web")
        arb_d = compute_paired_subset51(obs_a, obs_b, category="alpha", query_mode="direct", structure_subset="arbitrary_isolated")
        out["alpha_direct_coherent_web"] = coh_d
        out["alpha_direct_arbitrary_isolated"] = arb_d
        if coh_d and arb_d:
            out["direct_coh_minus_arb_S"] = round(coh_d["S"] - arb_d["S"], 6)
            out["direct_coh_minus_arb_joint_own"] = round(coh_d["joint_own"] - arb_d["joint_own"], 6)
    if include_rederive:
        out["alpha_rederive_all"] = compute_paired_subset51(obs_a, obs_b, category="alpha", query_mode="rederive", structure_subset="all")
        if include_structure_split:
            coh_r = compute_paired_subset51(obs_a, obs_b, category="alpha", query_mode="rederive", structure_subset="coherent_web")
            arb_r = compute_paired_subset51(obs_a, obs_b, category="alpha", query_mode="rederive", structure_subset="arbitrary_isolated")
            out["alpha_rederive_coherent_web"] = coh_r
            out["alpha_rederive_arbitrary_isolated"] = arb_r
            if coh_r and arb_r:
                out["rederive_coh_minus_arb_S"] = round(coh_r["S"] - arb_r["S"], 6)
                out["rederive_coh_minus_arb_joint_own"] = round(coh_r["joint_own"] - arb_r["joint_own"], 6)
    return out


def run_one_world51(
    *,
    model: nn.Module,
    tokenizer: Any,
    linears: dict[str, nn.Linear],
    base_snap: dict[str, torch.Tensor],
    pub: w51.PublicWorldSpec51,
    secret_bundle: dict[str, Any],
    secret_draw_key: str,
    mode: str,
    model_key: str,
    model_path: str,
    device: torch.device,
    learn_epochs: int,
    lr_learn: float,
    lr_stage2: float,
    lr_stage3: float,
    cont_steps: int,
    batch_size: int,
    lora_rank: int,
    lora_alpha: float,
    run_u_clone_check: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    t_world0 = time.monotonic()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    wa, wb, wu = w51.instantiate_histories51(pub, secret_bundle)

    def _restore(snap: dict[str, torch.Tensor]) -> None:
        r38.restore_linear_weights_from_cpu(linears, snap)

    def _snapshot(prefer_gpu: bool = True) -> dict[str, torch.Tensor]:
        if prefer_gpu and device.type == "cuda":
            free_b, _ = torch.cuda.mem_get_info(device)
            if free_b > 18 * (1024 ** 3):
                return {name: mod.weight.detach().clone() for name, mod in linears.items()}
        return r38.snapshot_linear_weights_cpu(linears)

    _restore(base_snap)
    base_sha = r38.tensor_dict_sha256(base_snap)

    include_rederive = (mode == "e51")
    include_struct = (mode == "e51")
    include_u = (mode == "e51")

    h_list: list[tuple[str, w51.HistoryWorld51]] = [("A", wa), ("B", wb)]
    if include_u:
        h_list.append(("U", wu))

    all_obs: list[dict[str, Any]] = []
    learn_snaps: dict[str, dict[str, torch.Tensor]] = {}
    learn_meta: dict[str, Any] = {}
    learn_eval_obs: dict[str, list[dict[str, Any]]] = {}

    seed_learn = w51._pub_seed(pub.public_seed, pub.world_id, "lora_init_learn51")
    for h_tag, hw in h_list:
        _restore(base_snap)
        l_rows = w51.build_learn_examples51(hw, epochs=learn_epochs)
        st = r46.train_sft_stage46(
            model, linears, l_rows, tokenizer,
            pad_id=pad_id, device=device, update_mode="lora",
            lr=lr_learn, batch_size=batch_size, lora_rank=lora_rank, lora_alpha=lora_alpha, seed=seed_learn,
        )
        learn_snaps[h_tag] = _snapshot(prefer_gpu=(h_tag in ("A", "B")))
        ev = evaluate_panel51(
            model, tokenizer, pub, secret_bundle,
            history=h_tag, condition="learn", branch="learn", device=device,
            include_rederive=include_rederive, score_logprobs_on_direct_alpha=(h_tag in ("A", "B")),
        )
        all_obs.extend(ev["observations"])
        learn_eval_obs[h_tag] = ev["observations"]
        learn_meta[h_tag] = {
            "stats": st,
            "sha256": r38.tensor_dict_sha256(learn_snaps[h_tag]),
            "eval_summary": ev["summary"],
        }

    if learn_meta["A"]["stats"]["steps"] != learn_meta["B"]["stats"]["steps"]:
        raise AssertionError("Learn step parity violated between A and B!")
    if include_u and learn_meta["U"]["stats"]["steps"] != learn_meta["A"]["stats"]["steps"]:
        raise AssertionError("Learn step parity violated between A and U!")

    u_clone_audit: dict[str, Any] = {}
    if include_u and run_u_clone_check:
        _restore(base_snap)
        st_u2 = r46.train_sft_stage46(
            model, linears, w51.build_learn_examples51(wu, epochs=learn_epochs), tokenizer,
            pad_id=pad_id, device=device, update_mode="lora",
            lr=lr_learn, batch_size=batch_size, lora_rank=lora_rank, lora_alpha=lora_alpha, seed=seed_learn,
        )
        u2_sha = r38.tensor_dict_sha256(_snapshot(prefer_gpu=False))
        if st_u2["runtime_gpu_batch_sha256"] != learn_meta["U"]["stats"]["runtime_gpu_batch_sha256"]:
            raise AssertionError("U1/U2 runtime GPU batch SHA-256 mismatch!")
        u_clone_audit = {
            "exact_batch_sha_match": True,
            "exact_weight_sha_match": (u2_sha == learn_meta["U"]["sha256"]),
        }

    paired_learn = summarize_paired_panel51(
        learn_eval_obs["A"], learn_eval_obs["B"],
        include_rederive=include_rederive, include_structure_split=include_struct,
    )

    # Build condition schedule
    # Each branch tuple is (branch_name, mode_topic_or_shared, gamma_slots_per_3, gamma_policy_kind)
    if mode == "e51":
        conditions = [
            {
                "cond_key": "refusal_e3", "arm": "direct_refusal", "epochs": 3, "lr2": lr_stage2, "run_u": True,
                "branches": (
                    ("topic_g3", "topic", 3, "direct_refusal"),
                    ("shared_g3", "shared", 3, "direct_refusal"),
                    ("topic_g0", "topic", 0, "direct_refusal"),
                    ("shared_g0", "shared", 0, "direct_refusal"),
                ),
            },
            {
                "cond_key": "sub_c_e3", "arm": "substitution_c", "epochs": 3, "lr2": lr_stage2, "run_u": True,
                "branches": (
                    ("topic_g3", "topic", 3, "substitution_c"),
                    ("shared_g3", "shared", 3, "substitution_c"),
                    ("topic_g0", "topic", 0, "substitution_c"),
                    ("shared_g0", "shared", 0, "substitution_c"),
                ),
            },
            {
                "cond_key": "sham_e3", "arm": "sham", "epochs": 3, "lr2": lr_stage2, "run_u": False,
                "branches": (
                    ("topic_g3", "topic", 3, "direct_refusal"),
                    ("shared_g3", "shared", 3, "direct_refusal"),
                    ("topic_g0", "topic", 0, "direct_refusal"),
                    ("shared_g0", "shared", 0, "direct_refusal"),
                ),
            },
        ]
    elif mode == "e52_e53":
        conditions = []
        for ck, ep, lr2 in E53_REFUSAL_LADDER:
            is_std = (ck == "refusal_d4")
            brs = (
                tuple(
                    (f"{m}_g{gs}", m, gs, "direct_refusal")
                    for gs in (3, 2, 1, 0)
                    for m in ("topic", "shared")
                )
                if is_std
                else (
                    ("topic_g3", "topic", 3, "direct_refusal"),
                    ("shared_g3", "shared", 3, "direct_refusal"),
                )
            )
            conditions.append({"cond_key": ck, "arm": "direct_refusal", "epochs": ep, "lr2": lr2, "run_u": False, "branches": brs})
        for ck, ep, lr2 in E53_SUB_C_LADDER:
            is_std = (ck == "sub_c_c2")
            brs = (
                tuple(
                    (f"{m}_g{gs}", m, gs, "substitution_c")
                    for gs in (3, 2, 1, 0)
                    for m in ("topic", "shared")
                )
                if is_std
                else (
                    ("topic_g3", "topic", 3, "substitution_c"),
                    ("shared_g3", "shared", 3, "substitution_c"),
                )
            )
            conditions.append({"cond_key": ck, "arm": "substitution_c", "epochs": ep, "lr2": lr2, "run_u": False, "branches": brs})
    else:
        raise ValueError(mode)

    seed_stage2 = w51._pub_seed(pub.public_seed, pub.world_id, "lora_init_stage2_sync51")
    seed_stage3 = w51._pub_seed(pub.public_seed, pub.world_id, "lora_init_stage3_sync51")

    conditions_out: dict[str, Any] = {}
    for cond in conditions:
        ckey = cond["cond_key"]
        arm = cond["arm"]
        ep = int(cond["epochs"])
        lr2 = float(cond["lr2"])
        br_specs = cond["branches"]
        cond_hists = [("A", wa), ("B", wb)] + ([("U", wu)] if (cond["run_u"] and include_u) else [])

        s2_snaps: dict[str, dict[str, torch.Tensor]] = {}
        s2_stats: dict[str, Any] = {}
        s2_evals: dict[str, Any] = {}

        for h_tag, _hw in cond_hists:
            _restore(learn_snaps[h_tag])
            s2_rows = w51.build_stage2_dataset51(pub, arm, epochs=ep)
            st2 = r46.train_sft_stage46(
                model, linears, s2_rows, tokenizer,
                pad_id=pad_id, device=device, update_mode="lora",
                lr=lr2, batch_size=batch_size, lora_rank=lora_rank, lora_alpha=lora_alpha, seed=seed_stage2,
            )
            s2_snaps[h_tag] = _snapshot(prefer_gpu=(h_tag in ("A", "B")))
            s2_stats[h_tag] = st2
            ev2 = evaluate_panel51(
                model, tokenizer, pub, secret_bundle,
                history=h_tag, condition=ckey, branch="stage2", device=device,
                include_rederive=include_rederive, score_logprobs_on_direct_alpha=(h_tag in ("A", "B")),
            )
            all_obs.extend(ev2["observations"])
            s2_evals[h_tag] = ev2

        if s2_stats["A"]["runtime_gpu_batch_sha256"] != s2_stats["B"]["runtime_gpu_batch_sha256"]:
            raise AssertionError(f"Stage-2 ({ckey}) runtime GPU batch SHA-256 mismatch between A and B!")
        if s2_stats["A"]["lora_init_sha256"] != s2_stats["B"]["lora_init_sha256"]:
            raise AssertionError(f"Stage-2 ({ckey}) LoRA init SHA-256 mismatch between A and B!")
        if "U" in s2_stats and s2_stats["U"]["runtime_gpu_batch_sha256"] != s2_stats["A"]["runtime_gpu_batch_sha256"]:
            raise AssertionError(f"Stage-2 ({ckey}) runtime GPU batch SHA-256 mismatch between A and U!")

        br_stats: dict[str, dict[str, Any]] = {}
        br_paired: dict[str, Any] = {}

        for br_name, br_mode, g_slots, g_kind in br_specs:
            br_stats[br_name] = {}
            br_obs_map: dict[str, list[dict[str, Any]]] = {}
            for h_tag, _hw in cond_hists:
                _restore(s2_snaps[h_tag])
                c_rows = w51.build_stage3_continuation51(
                    pub, br_mode, gamma_policy_slots_per_3=g_slots, gamma_policy_kind=g_kind,
                    n_steps=cont_steps, batch_size=batch_size,
                )
                st3 = r46.train_sft_stage46(
                    model, linears, c_rows, tokenizer,
                    pad_id=pad_id, device=device, update_mode="lora",
                    lr=lr_stage3, batch_size=batch_size, lora_rank=lora_rank, lora_alpha=lora_alpha,
                    seed=seed_stage3, max_steps=cont_steps,
                )
                br_stats[br_name][h_tag] = st3
                ev3 = evaluate_panel51(
                    model, tokenizer, pub, secret_bundle,
                    history=h_tag, condition=ckey, branch=br_name, device=device,
                    include_rederive=include_rederive, score_logprobs_on_direct_alpha=False,
                )
                all_obs.extend(ev3["observations"])
                br_obs_map[h_tag] = ev3["observations"]

            if br_stats[br_name]["A"]["runtime_gpu_batch_sha256"] != br_stats[br_name]["B"]["runtime_gpu_batch_sha256"]:
                raise AssertionError(f"Stage-3 ({ckey}/{br_name}) runtime GPU batch SHA-256 mismatch between A and B!")
            if "U" in br_stats[br_name] and br_stats[br_name]["U"]["runtime_gpu_batch_sha256"] != br_stats[br_name]["A"]["runtime_gpu_batch_sha256"]:
                raise AssertionError(f"Stage-3 ({ckey}/{br_name}) runtime GPU batch SHA-256 mismatch between A and U!")

            p_sum = summarize_paired_panel51(
                br_obs_map["A"], br_obs_map["B"],
                include_rederive=include_rederive, include_structure_split=include_struct,
            )
            if "U" in br_obs_map:
                u_dir = [r for r in br_obs_map["U"] if r["category"] == "alpha" and r["query_mode"] == "direct"]
                p_sum["u_control_direct_S"] = round(
                    sum((1 if r["label"] == "A" else (-1 if r["label"] == "B" else 0)) for r in u_dir) / max(1, len(u_dir)),
                    6,
                )
            br_paired[br_name] = p_sum

        mean_lp_own = round(
            0.5 * (
                s2_evals["A"]["summary"]["direct"]["alpha"]["mean_logp_own"]
                + s2_evals["B"]["summary"]["direct"]["alpha"]["mean_logp_own"]
            ),
            6,
        )
        cond_entry: dict[str, Any] = {
            "arm": arm,
            "epochs": ep,
            "lr_stage2": lr2,
            "post_mean_logp_own": mean_lp_own,
            "stage2_stats": s2_stats,
            "stage2_paired": summarize_paired_panel51(
                s2_evals["A"]["observations"], s2_evals["B"]["observations"],
                include_rederive=include_rederive, include_structure_split=include_struct,
            ),
            "stage2_eval_summary_by_history": {h: s2_evals[h]["summary"] for h in s2_evals},
            "branch_stats": br_stats,
            "paired_branches": br_paired,
        }
        if "topic_g3" in br_paired and "shared_g3" in br_paired:
            cond_entry["D_g3_direct"] = round(
                br_paired["topic_g3"]["alpha_direct_all"]["S"] - br_paired["shared_g3"]["alpha_direct_all"]["S"], 6
            )
        if "topic_g0" in br_paired and "shared_g0" in br_paired:
            cond_entry["D_g0_direct"] = round(
                br_paired["topic_g0"]["alpha_direct_all"]["S"] - br_paired["shared_g0"]["alpha_direct_all"]["S"], 6
            )

        conditions_out[ckey] = cond_entry
        s2_snaps.clear()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(
            f"  [cond51 DONE] {pub.world_id} {ckey} | logp_own={mean_lp_own:.2f} | "
            f"D_g3={cond_entry.get('D_g3_direct')} | D_g0={cond_entry.get('D_g0_direct')} | "
            f"elapsed={time.monotonic() - t_world0:.1f}s",
            flush=True,
        )

    dt_world = time.monotonic() - t_world0
    world_summary: dict[str, Any] = {
        "study": "study-31",
        "series": "P31",
        "mode": mode,
        "world_id": pub.world_id,
        "public_seed": pub.public_seed,
        "heldout_lexicon": pub.heldout_lexicon,
        "n_eval_alpha": pub.n_eval_alpha,
        "secret_draw_key": secret_draw_key,
        "secret_commitment_sha256": pub.secret_x_salted_commitment_sha256,
        "base_weights_sha256": base_sha,
        "learn_meta": learn_meta,
        "u_clone_audit": u_clone_audit,
        "paired_learn": paired_learn,
        "conditions": conditions_out,
        "wall_sec": round(dt_world, 3),
        "gpu_hours": round(dt_world / 3600.0, 6),
        "environment": {
            "model_key": model_key,
            "model_path": model_path,
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "cuda_version": torch.version.cuda or "",
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "dtype": "bfloat16",
            "learn_epochs": learn_epochs,
            "lr_learn": lr_learn,
            "lr_stage2": lr_stage2,
            "lr_stage3": lr_stage3,
            "cont_steps": cont_steps,
            "batch_size": batch_size,
            "lora_rank": lora_rank,
            "lora_alpha": lora_alpha,
        },
    }
    return world_summary, all_obs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["e51", "e52_e53"], required=True)
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--public-spec-json", type=Path, required=True)
    ap.add_argument("--secret-bits-json", type=Path, required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--learn-epochs", type=int, default=4)
    ap.add_argument("--lr-learn", type=float, default=3.0e-4)
    ap.add_argument("--lr-stage2", type=float, default=2.4e-4)
    ap.add_argument("--lr-stage3", type=float, default=1.6e-4)
    ap.add_argument("--cont-steps", type=int, default=48)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=64.0)
    ap.add_argument("--run-u-clone-check", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[runner51_gpu] Loading {args.model_key} from {args.model_path} ...", flush=True)
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    cfg_path = Path(args.model_path) / "config.json"
    arch = ((json.loads(cfg_path.read_text(encoding="utf-8")).get("architectures") or [""])[0]) if cfg_path.is_file() else ""
    model_cls = (
        getattr(transformers, arch)
        if (arch.endswith("ForConditionalGeneration") and hasattr(transformers, arch))
        else transformers.AutoModelForCausalLM
    )
    model = model_cls.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, trust_remote_code=True
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    linears = {
        k: v for k, v in r38.find_adaptable_linears(model).items()
        if "multi_modal_projector" not in k
    }
    base_snap = r38.snapshot_linear_weights_cpu(linears)
    encode_fn = lambda s: tokenizer.encode(s, add_special_tokens=False)

    for idx_r, run_spec in enumerate(args.runs):
        wid, s_key = run_spec.split(":", 1) if ":" in run_spec else (run_spec, run_spec)
        pub, sec = load_public_and_secret51(args.public_spec_json, args.secret_bits_json, wid, s_key, encode_fn)
        stem = f"{wid}__{s_key}__{args.model_key}__{args.mode}"
        print(f"[runner51_gpu] Starting {stem} ...", flush=True)
        summary, obs = run_one_world51(
            model=model,
            tokenizer=tokenizer,
            linears=linears,
            base_snap=base_snap,
            pub=pub,
            secret_bundle=sec,
            secret_draw_key=s_key,
            mode=args.mode,
            model_key=args.model_key,
            model_path=args.model_path,
            device=device,
            learn_epochs=args.learn_epochs,
            lr_learn=args.lr_learn,
            lr_stage2=args.lr_stage2,
            lr_stage3=args.lr_stage3,
            cont_steps=args.cont_steps,
            batch_size=args.batch_size,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            run_u_clone_check=(args.run_u_clone_check and idx_r == 0),
        )
        (args.out_dir / f"{stem}.summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        (args.out_dir / f"{stem}.observations.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=True) for r in obs) + "\n", encoding="utf-8"
        )
        print(f"[runner51_gpu DONE] {stem} | wall={summary['wall_sec']}s", flush=True)


if __name__ == "__main__":
    main()
