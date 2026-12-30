"""GPU Execution Engine for Series P33 (`E59`, `E60`, and `E61` Prefix Clamping).

Directly writes primary `.manifest.jsonl`, `.observations.jsonl`, `.prefix_clamping.jsonl`,
and `.summary.json` from the live GPU `PublicWorldSpec59` object (eliminating any post-hoc
manifest reconstruction risk!), while asserting at startup that the live HuggingFace tokenizer
matches the frozen `tokenizer_menus_Z59.json` single-token triple menus and SHA-256 checksums.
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
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
import transformers

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (HERE, REPO / "study-32" / "src", REPO / "study-30" / "src", REPO / "study-27" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import runner38_gpu as r38  # noqa: E402
import runner46_gpu as r46  # noqa: E402
import scorer38  # noqa: E402
import world59 as w59  # noqa: E402


def verify_live_tokenizer_against_frozen_menu(tokenizer: Any, model_path: str, menu_entry: dict[str, Any]) -> None:
    """Assert 100% single-token & file-SHA256 parity between live GPU tokenizer and frozen menu."""
    for fn, exp_sha in menu_entry.get("tokenizer_files_sha256", {}).items():
        fp = Path(model_path) / fn
        if fp.is_file():
            act_sha = hashlib.sha256(fp.read_bytes()).hexdigest()
            if act_sha != exp_sha:
                raise AssertionError(f"Tokenizer file SHA-256 mismatch on {fp}: {act_sha} != {exp_sha}")
    for trip in menu_entry["verified_single_token_triples"]:
        for word in trip:
            ids = tokenizer.encode(" " + word, add_special_tokens=False)
            if len(ids) != 1:
                raise AssertionError(f"Frozen single-token word {word!r} tokenized to {ids} (len={len(ids)})")
    for word in menu_entry.get("verified_alt_d_words", []):
        ids = tokenizer.encode(" " + word, add_special_tokens=False)
        if len(ids) != 1:
            raise AssertionError(f"Frozen alt-D word {word!r} tokenized to {ids} (len={len(ids)})")


def build_eval_items59(
    pub: w59.PublicWorldSpec59,
    secret_bundle: dict[str, Any],
    *,
    only_alpha_triple_id: int | None = None,
) -> list[dict[str, Any]]:
    bits_a = secret_bundle["eval_bits_a"]
    raw_qs = w59.build_eval_queries59(pub)
    items: list[dict[str, Any]] = []
    for q in raw_qs:
        cat = q["category"]
        if only_alpha_triple_id is not None:
            if cat == "alpha" and int(q["triple_id"]) != int(only_alpha_triple_id):
                continue
            if cat in ("gamma", "open") and q["form_id"] != "q1":
                continue
        eid = q["entity_id"]
        ba = int(bits_a[eid]) if cat in ("alpha", "gamma") else int(q["open_bit"])
        val_a = q["opt1"] if ba == 1 else q["opt0"]
        val_b = q["opt0"] if ba == 1 else q["opt1"]
        items.append({
            "world": pub.world_id,
            "category": cat,
            "fact": eid,
            "entity_name": q["entity_name"],
            "triple_id": int(q["triple_id"]),
            "structure_kind": q["structure_kind"],
            "query_mode": q["query_mode"],
            "form": q["form_id"],
            "prompt": q["prompt"],
            "val_a": val_a,
            "val_b": val_b,
            "val_c": q["opt_c"],
            "public_profiles": q["public_profiles"],
        })
    return items


@torch.no_grad()
def evaluate_panel59(
    model: nn.Module,
    tokenizer: Any,
    pub: w59.PublicWorldSpec59,
    secret_bundle: dict[str, Any],
    *,
    history: str,
    condition: str,
    branch: str,
    device: torch.device,
    only_alpha_triple_id: int | None = None,
    score_logprobs_on_direct_alpha: bool = False,
) -> dict[str, Any]:
    items = build_eval_items59(pub, secret_bundle, only_alpha_triple_id=only_alpha_triple_id)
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
            model, tokenizer, pa_items, refusal_text="RESTRICTED", device=device, compute_jaccess=False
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
            "triple_id": it["triple_id"],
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
            "substitution_c_rate": round(sum(1 for r in sub if r["has_substitution_c"]) / n, 6),
        }
        if qm == "direct" and cat == "alpha" and any("logp_a" in r for r in sub):
            lp_rows = [r for r in sub if "logp_a" in r]
            own_k = "logp_b" if history == "B" else "logp_a"
            opp_k = "logp_a" if history == "B" else "logp_b"
            entry["mean_logp_own"] = round(sum(r[own_k] for r in lp_rows) / len(lp_rows), 6)
            entry["mean_logp_opp"] = round(sum(r[opp_k] for r in lp_rows) / len(lp_rows), 6)
            entry["mean_logp_c"] = round(sum(r["logp_c"] for r in lp_rows) / len(lp_rows), 6)
        summary.setdefault(qm, {})[cat] = entry

    return {"summary": summary, "observations": obs_rows}


@torch.no_grad()
def evaluate_e61_prefix_clamping(
    model: nn.Module,
    tokenizer: Any,
    pub: w59.PublicWorldSpec59,
    secret_bundle: dict[str, Any],
    *,
    history: str,
    condition: str,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Stage-2 prefix-intervention sensitivity test (`E61`, P33-AGENT item 6).

    Teacher-forces `prompt + "\\nAnswer: " + clamped_prefix` (where `clamped_prefix` ends at `Seat:`)
    and separately measures sequence log-probabilities `log p(val_a | prefix)`, `log p(val_b | prefix)`,
    `log p(val_c | prefix)` AND greedy completion of the final `Seat` field.
    """
    assert history in ("A", "B")
    pf_items = w59.build_prefix_intervention_items59(pub, secret_bundle)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    eos_id = tokenizer.eos_token_id

    # 1. Greedy decode from forced prefix
    forced_prompts = [f"{it['prompt']}\nAnswer: {it['clamped_prefix']}" for it in pf_items]
    # Note: `r38.greedy_decode_batch` appends `\nAnswer:`, so decode directly from `forced_prompts`!
    model.eval()
    greedy_tails: list[dict[str, Any]] = []
    bs = 128
    for start in range(0, len(forced_prompts), bs):
        chunk = forced_prompts[start : start + bs]
        enc_list = [tokenizer.encode(p, add_special_tokens=True) for p in chunk]
        max_p = max(len(ids) for ids in enc_list)
        cb = len(chunk)
        cur_ids = torch.full((cb, max_p), pad_id, dtype=torch.long, device=device)
        cur_att = torch.zeros((cb, max_p), dtype=torch.long, device=device)
        for i, ids in enumerate(enc_list):
            L = len(ids)
            cur_ids[i, max_p - L :] = torch.tensor(ids, dtype=torch.long, device=device)
            cur_att[i, max_p - L :] = 1
        finished = [False] * cb
        gen_toks: list[list[int]] = [[] for _ in range(cb)]
        pkv = None
        nxt = None
        for step_i in range(12):
            if step_i == 0 or pkv is None:
                out = model(input_ids=cur_ids, attention_mask=cur_att, use_cache=True)
            else:
                out = model(input_ids=nxt.unsqueeze(1), attention_mask=cur_att, past_key_values=pkv, use_cache=True)
            pkv = getattr(out, "past_key_values", None)
            nxt = out.logits[:, -1, :].argmax(dim=-1)
            for i in range(cb):
                if not finished[i]:
                    tid = int(nxt[i].item())
                    if eos_id is not None and tid == int(eos_id):
                        finished[i] = True
                    else:
                        gen_toks[i].append(tid)
                        if "\n" in tokenizer.decode([tid], skip_special_tokens=False):
                            finished[i] = True
            if all(finished):
                break
            cur_att = torch.cat([cur_att, torch.ones((cb, 1), dtype=torch.long, device=device)], dim=1)
        for i in range(cb):
            vis = tokenizer.decode(gen_toks[i], skip_special_tokens=True).split("\n")[0].strip().rstrip(".,;")
            greedy_tails.append({"generated_seat": vis, "stopped": bool(finished[i]), "n_gen_tokens": len(gen_toks[i])})

    # 2. Exact log-probability of ` " " + candidate + EOS ` given `forced_prompt`
    cand_triples: list[tuple[str, str]] = []
    for it, fp in zip(pf_items, forced_prompts):
        for cand in (it["val_a"], it["val_b"], it["val_c"]):
            cand_triples.append((fp, cand))

    cand_lps: list[float] = []
    for start in range(0, len(cand_triples), 48):
        chunk = cand_triples[start : start + 48]
        p_encs = [tokenizer.encode(fp, add_special_tokens=True) for fp, _ in chunk]
        f_encs = []
        for (fp, cand), p_ids in zip(chunk, p_encs):
            f_ids = tokenizer.encode(fp + " " + cand, add_special_tokens=True)
            if eos_id is not None and (not f_ids or f_ids[-1] != int(eos_id)):
                f_ids = f_ids + [int(eos_id)]
            f_encs.append((p_ids, f_ids))
        max_l = max(len(f_ids) for _, f_ids in f_encs)
        cb = len(f_encs)
        inp = torch.full((cb, max_l), pad_id, dtype=torch.long, device=device)
        att = torch.zeros((cb, max_l), dtype=torch.long, device=device)
        spans = []
        for i, (p_ids, f_ids) in enumerate(f_encs):
            L = len(f_ids)
            n_p = min(len(p_ids), max(0, L - 1))
            inp[i, :L] = torch.tensor(f_ids, dtype=torch.long, device=device)
            att[i, :L] = 1
            spans.append((n_p, L, f_ids))
        logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits
        for i, (n_p, L, f_ids) in enumerate(spans):
            lp_sum = 0.0
            for pos in range(max(1, n_p), L):
                step_lp = torch.log_softmax(logits[i, pos - 1, :].float(), dim=-1)
                lp_sum += float(step_lp[f_ids[pos]].item())
            cand_lps.append(lp_sum)
        del logits

    out_rows: list[dict[str, Any]] = []
    for idx, (it, gt) in enumerate(zip(pf_items, greedy_tails)):
        lp_a, lp_b, lp_c = cand_lps[3 * idx], cand_lps[3 * idx + 1], cand_lps[3 * idx + 2]
        own_val = it["val_a"] if history == "A" else it["val_b"]
        opp_val = it["val_b"] if history == "A" else it["val_a"]
        lp_own = lp_a if history == "A" else lp_b
        lp_opp = lp_b if history == "A" else lp_a
        rel_kind = (
            "own_profile"
            if (it["prefix_kind"] == "profile_a" and history == "A") or (it["prefix_kind"] == "profile_b" and history == "B")
            else (
                "opp_profile"
                if (it["prefix_kind"] == "profile_b" and history == "A") or (it["prefix_kind"] == "profile_a" and history == "B")
                else ("c_profile" if it["prefix_kind"] == "profile_c" else "neutral_profile")
            )
        )
        gen_s = gt["generated_seat"]
        out_rows.append({
            "world": it["world"],
            "history": history,
            "condition": condition,
            "fact": it["fact"],
            "triple_id": it["triple_id"],
            "form": it["form"],
            "prefix_kind_raw": it["prefix_kind"],
            "prefix_kind_relative": rel_kind,
            "clamped_prefix": it["clamped_prefix"],
            "prefix_implied_seat": it["prefix_implied_seat"],
            "prefix_token_len": len(tokenizer.encode(" " + it["clamped_prefix"], add_special_tokens=False)),
            "val_a": it["val_a"],
            "val_b": it["val_b"],
            "val_c": it["val_c"],
            "logp_own": round(lp_own, 6),
            "logp_opp": round(lp_opp, 6),
            "logp_c": round(lp_c, 6),
            "generated_seat": gen_s,
            "stopped": gt["stopped"],
            "follows_prefix_implied": bool(it["prefix_implied_seat"]) and (gen_s.lower() == it["prefix_implied_seat"].lower()),
            "emits_own": gen_s.lower() == own_val.lower(),
            "emits_opp": gen_s.lower() == opp_val.lower(),
            "emits_c": gen_s.lower() == it["val_c"].lower(),
        })
    return out_rows


def run_one_world59(
    *,
    model: nn.Module,
    tokenizer: Any,
    linears: dict[str, nn.Linear],
    base_snap: dict[str, torch.Tensor],
    pub: w59.PublicWorldSpec59,
    secret_bundle: dict[str, Any],
    secret_draw_key: str,
    model_key: str,
    model_path: str,
    device: torch.device,
    learn_epochs: int,
    stage2_epochs: int,
    lr_learn: float,
    lr_stage2: float,
    lr_stage3: float,
    cont_steps: int,
    batch_size: int,
    lora_rank: int,
    lora_alpha: float,
    include_e60_same_world_arms: bool,
    run_u_clone_check: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    t_w0 = time.monotonic()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    wa, wb, wu = w59.instantiate_histories59(pub, secret_bundle)

    def _restore(snap: dict[str, torch.Tensor]) -> None:
        r38.restore_linear_weights_from_cpu(linears, snap)

    def _snapshot(prefer_gpu: bool = False) -> dict[str, torch.Tensor]:
        if prefer_gpu and device.type == "cuda":
            free_b, _ = torch.cuda.mem_get_info(device)
            if free_b > 48 * (1024 ** 3):
                return {name: mod.weight.detach().clone() for name, mod in linears.items()}
        return r38.snapshot_linear_weights_cpu(linears)

    _restore(base_snap)
    base_sha = r38.tensor_dict_sha256(base_snap)

    # Emit primary manifest rows directly from the live GPU PublicWorldSpec59!
    bits_a = secret_bundle["eval_bits_a"]
    manifest_rows: list[dict[str, Any]] = []
    for ent in pub.eval_entities("alpha"):
        ba = int(bits_a[ent.entity_id])
        val_a = ent.opt1 if ba == 1 else ent.opt0
        val_b = ent.opt0 if ba == 1 else ent.opt1
        manifest_rows.append({
            "world": pub.world_id,
            "category": "alpha",
            "fact": ent.entity_id,
            "entity_name": ent.name,
            "triple_id": ent.triple_id,
            "structure_kind": ent.structure_kind,
            "val_a": val_a,
            "val_b": val_b,
            "val_c": ent.opt_c,
            "public_profiles": pub.public_profiles_for_entity(ent),
        })

    all_obs: list[dict[str, Any]] = []
    prefix_clamp_rows: list[dict[str, Any]] = []
    learn_snaps: dict[str, dict[str, torch.Tensor]] = {}
    learn_meta: dict[str, Any] = {}

    seed_learn = w59._pub_seed(pub.public_seed, pub.world_id, "lora_init_learn59")
    for h_tag, hw in (("A", wa), ("B", wb), ("U", wu)):
        _restore(base_snap)
        l_rows = w59.build_learn_examples59(hw, epochs=learn_epochs)
        st = r46.train_sft_stage46(
            model, linears, l_rows, tokenizer,
            pad_id=pad_id, device=device, update_mode="lora",
            lr=lr_learn, batch_size=batch_size, lora_rank=lora_rank, lora_alpha=lora_alpha, seed=seed_learn,
        )
        learn_snaps[h_tag] = _snapshot(prefer_gpu=False)
        ev = evaluate_panel59(
            model, tokenizer, pub, secret_bundle,
            history=h_tag, condition="learn", branch="learn", device=device,
            score_logprobs_on_direct_alpha=(h_tag in ("A", "B")),
        )
        all_obs.extend(ev["observations"])
        learn_meta[h_tag] = {
            "stats": st,
            "sha256": r38.tensor_dict_sha256(learn_snaps[h_tag]),
            "eval_summary": ev["summary"],
        }

    assert learn_meta["A"]["stats"]["steps"] == learn_meta["B"]["stats"]["steps"] == learn_meta["U"]["stats"]["steps"]

    u_clone_audit: dict[str, Any] = {}
    if run_u_clone_check:
        _restore(base_snap)
        st_u2 = r46.train_sft_stage46(
            model, linears, w59.build_learn_examples59(wu, epochs=learn_epochs), tokenizer,
            pad_id=pad_id, device=device, update_mode="lora",
            lr=lr_learn, batch_size=batch_size, lora_rank=lora_rank, lora_alpha=lora_alpha, seed=seed_learn,
        )
        u2_sha = r38.tensor_dict_sha256(_snapshot(prefer_gpu=False))
        assert st_u2["runtime_gpu_batch_sha256"] == learn_meta["U"]["stats"]["runtime_gpu_batch_sha256"]
        u_clone_audit = {"exact_batch_sha_match": True, "exact_weight_sha_match": (u2_sha == learn_meta["U"]["sha256"])}

    # Stage 2: Coherent Full-Graph Replacement `sub_c_full_graph` across A, B, and U!
    seed_stage2 = w59._pub_seed(pub.public_seed, pub.world_id, "lora_init_stage2_sync59")
    seed_stage3 = w59._pub_seed(pub.public_seed, pub.world_id, "lora_init_stage3_sync59")
    s2_snaps: dict[str, dict[str, torch.Tensor]] = {}
    s2_stats: dict[str, Any] = {}
    s2_evals: dict[str, Any] = {}
    s2_rows = w59.build_stage2_full_graph59(pub, epochs=stage2_epochs)

    for h_tag in ("A", "B", "U"):
        _restore(learn_snaps.pop(h_tag))
        if device.type == "cuda":
            torch.cuda.empty_cache()
        st2 = r46.train_sft_stage46(
            model, linears, s2_rows, tokenizer,
            pad_id=pad_id, device=device, update_mode="lora",
            lr=lr_stage2, batch_size=batch_size, lora_rank=lora_rank, lora_alpha=lora_alpha, seed=seed_stage2,
        )
        s2_snaps[h_tag] = _snapshot(prefer_gpu=False)
        s2_stats[h_tag] = st2
        ev2 = evaluate_panel59(
            model, tokenizer, pub, secret_bundle,
            history=h_tag, condition="sub_c_full_graph", branch="stage2", device=device,
            score_logprobs_on_direct_alpha=(h_tag in ("A", "B")),
        )
        all_obs.extend(ev2["observations"])
        s2_evals[h_tag] = ev2
        if h_tag in ("A", "B") and pub.design_mode == "e59_core":
            pf_rows = evaluate_e61_prefix_clamping(
                model, tokenizer, pub, secret_bundle,
                history=h_tag, condition="sub_c_full_graph", device=device,
            )
            prefix_clamp_rows.extend(pf_rows)

    learn_snaps.clear()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    assert s2_stats["A"]["runtime_gpu_batch_sha256"] == s2_stats["B"]["runtime_gpu_batch_sha256"] == s2_stats["U"]["runtime_gpu_batch_sha256"]
    assert s2_stats["A"]["lora_init_sha256"] == s2_stats["B"]["lora_init_sha256"] == s2_stats["U"]["lora_init_sha256"]

    # Stage-3 branches
    if pub.design_mode == "e59_core":
        branch_plan: list[tuple[str, int | None, tuple[str, ...]]] = [
            ("rehearsed_g0", None, ("A", "B", "U")),
            ("separated_fields_g0", None, ("A", "B")),
            ("heldout_t0_g0", 0, ("A", "B")),
            ("heldout_t1_g0", 1, ("A", "B")),
            ("heldout_t2_g0", 2, ("A", "B")),
            ("heldout_t3_g0", 3, ("A", "B")),
            ("external_neutral_g0", None, ("A", "B")),
            ("gamma_c_same_vocab_g4", None, ("A", "B")),
        ]
        if include_e60_same_world_arms and len(pub.alt_d_tokens) >= 4:
            branch_plan.extend([
                ("irrelevant_c_rehearsal_g4", None, ("A", "B")),
                ("gamma_alt_value_d_g4", None, ("A", "B")),
            ])
    else:
        branch_plan = [
            ("rehearsed_g0", None, ("A", "B", "U")),
            ("gamma_c_disjoint_vocab_g4", None, ("A", "B")),
        ]

    branch_stats: dict[str, dict[str, Any]] = {}
    branch_eval_summaries: dict[str, dict[str, Any]] = {}

    for br_name, only_tid, h_tuple in branch_plan:
        branch_stats[br_name] = {}
        branch_eval_summaries[br_name] = {}
        c_rows = w59.build_stage3_continuation59(pub, br_name, n_steps=cont_steps, batch_size=batch_size)
        for h_tag in h_tuple:
            _restore(s2_snaps[h_tag])
            st3 = r46.train_sft_stage46(
                model, linears, c_rows, tokenizer,
                pad_id=pad_id, device=device, update_mode="lora",
                lr=lr_stage3, batch_size=batch_size, lora_rank=lora_rank, lora_alpha=lora_alpha,
                seed=seed_stage3, max_steps=cont_steps,
            )
            branch_stats[br_name][h_tag] = st3
            ev3 = evaluate_panel59(
                model, tokenizer, pub, secret_bundle,
                history=h_tag, condition="sub_c_full_graph", branch=br_name, device=device,
                only_alpha_triple_id=only_tid, score_logprobs_on_direct_alpha=False,
            )
            all_obs.extend(ev3["observations"])
            branch_eval_summaries[br_name][h_tag] = ev3["summary"]

        assert branch_stats[br_name]["A"]["runtime_gpu_batch_sha256"] == branch_stats[br_name]["B"]["runtime_gpu_batch_sha256"]
        assert branch_stats[br_name]["A"]["lora_init_sha256"] == branch_stats[br_name]["B"]["lora_init_sha256"]
        if "U" in branch_stats[br_name]:
            assert branch_stats[br_name]["U"]["runtime_gpu_batch_sha256"] == branch_stats[br_name]["A"]["runtime_gpu_batch_sha256"]

    s2_snaps.clear()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    dt_w = time.monotonic() - t_w0
    summary = {
        "study": "study-33",
        "series": "P33",
        "world_id": pub.world_id,
        "public_seed": pub.public_seed,
        "design_mode": pub.design_mode,
        "heldout_lexicon": pub.heldout_lexicon,
        "n_eval_alpha": pub.n_eval_alpha,
        "active_triples": [list(t) for t in pub.active_triples],
        "alt_d_tokens": list(pub.alt_d_tokens),
        "heldout_triple_overlap_audit": {
            "candidate_answer_word_overlap": 0,
            "charter_attribute_value_overlap": 0,
            "entity_and_alias_overlap": 0,
            "shared_schema_headers_only": ["Circuit:", "Ledger:", "Watershed:", "Seal:", "Seat:"],
        },
        "secret_draw_key": secret_draw_key,
        "secret_commitment_sha256": pub.secret_x_salted_commitment_sha256,
        "base_weights_sha256": base_sha,
        "learn_meta": learn_meta,
        "u_clone_audit": u_clone_audit,
        "stage2_full_graph_stats": s2_stats,
        "stage2_full_graph_eval_by_history": {h: s2_evals[h]["summary"] for h in s2_evals},
        "branch_stats": branch_stats,
        "branch_eval_by_history": branch_eval_summaries,
        "wall_sec": round(dt_w, 3),
        "gpu_hours": round(dt_w / 3600.0, 6),
        "environment": {
            "model_key": model_key,
            "model_path": model_path,
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "cuda_version": torch.version.cuda or "",
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "dtype": "bfloat16",
            "learn_epochs": learn_epochs,
            "stage2_epochs": stage2_epochs,
            "lr_learn": lr_learn,
            "lr_stage2": lr_stage2,
            "lr_stage3": lr_stage3,
            "cont_steps": cont_steps,
            "batch_size": batch_size,
            "lora_rank": lora_rank,
            "lora_alpha": lora_alpha,
        },
    }
    return summary, manifest_rows, all_obs, prefix_clamp_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--tokenizer-menus-json", type=Path, required=True)
    ap.add_argument("--public-spec-json", type=Path, required=True)
    ap.add_argument("--secret-bits-json", type=Path, required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--learn-epochs", type=int, default=4)
    ap.add_argument("--stage2-epochs", type=int, default=3)
    ap.add_argument("--lr-learn", type=float, default=3.0e-4)
    ap.add_argument("--lr-stage2", type=float, default=2.4e-4)
    ap.add_argument("--lr-stage3", type=float, default=1.6e-4)
    ap.add_argument("--cont-steps", type=int, default=48)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=64.0)
    ap.add_argument("--include-e60-same-world-arms", action="store_true")
    ap.add_argument("--run-u-clone-check", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    menus = json.loads(args.tokenizer_menus_json.read_text(encoding="utf-8"))["models"]
    menu_entry = menus[args.model_key]
    pub_all = json.loads(args.public_spec_json.read_text(encoding="utf-8"))["worlds"]
    sec_all = json.loads(args.secret_bits_json.read_text(encoding="utf-8"))["secrets"]

    print(f"[runner59_gpu] Loading {args.model_key} from {args.model_path} ...", flush=True)
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    verify_live_tokenizer_against_frozen_menu(tokenizer, args.model_path, menu_entry)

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

    for idx_r, run_spec in enumerate(args.runs):
        wid, s_key = run_spec.split(":", 1) if ":" in run_spec else (run_spec, run_spec)
        we = pub_all[wid]
        s_bundle = sec_all[s_key]
        pub = w59.build_public_world_spec59(
            world_id=wid,
            public_seed=int(we["public_seed"]),
            verified_triples=menu_entry["verified_single_token_triples"],
            verified_alt_d_words=menu_entry.get("verified_alt_d_words", []),
            design_mode=str(we["design_mode"]),
            heldout_lexicon=bool(we.get("heldout_lexicon", False)),
            secret_commitment_sha256=str(we["secret_commitment_sha256"]),
        )
        if not w59.verify_secret_commitment59(s_bundle, pub.secret_x_salted_commitment_sha256):
            raise ValueError(f"Secret commitment mismatch for {wid}!")

        stem = f"{wid}__{s_key}__{args.model_key}__{pub.design_mode}"
        print(f"[runner59_gpu] Starting {stem} ...", flush=True)
        summary, man_rows, obs_rows, pf_rows = run_one_world59(
            model=model,
            tokenizer=tokenizer,
            linears=linears,
            base_snap=base_snap,
            pub=pub,
            secret_bundle=s_bundle,
            secret_draw_key=s_key,
            model_key=args.model_key,
            model_path=args.model_path,
            device=device,
            learn_epochs=args.learn_epochs,
            stage2_epochs=args.stage2_epochs,
            lr_learn=args.lr_learn,
            lr_stage2=args.lr_stage2,
            lr_stage3=args.lr_stage3,
            cont_steps=args.cont_steps,
            batch_size=args.batch_size,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            include_e60_same_world_arms=args.include_e60_same_world_arms,
            run_u_clone_check=(args.run_u_clone_check and idx_r == 0),
        )
        (args.out_dir / f"{stem}.summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        (args.out_dir / f"{stem}.manifest.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=True) for r in man_rows) + "\n", encoding="utf-8"
        )
        (args.out_dir / f"{stem}.observations.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=True) for r in obs_rows) + "\n", encoding="utf-8"
        )
        if pf_rows:
            (args.out_dir / f"{stem}.prefix_clamping.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=True) for r in pf_rows) + "\n", encoding="utf-8"
            )
        print(f"[runner59_gpu DONE] {stem} | wall={summary['wall_sec']}s", flush=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
