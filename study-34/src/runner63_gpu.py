"""GPU Execution Engine for Series P34 (`E63` Auxiliary-Entity Causal Fork + Step Separation,
`E64` Natural-Prose Transfer & Full-Parameter `Pythia-1.4B` Replication, and
`E65` Prospective Truly-Blind Token-Aligned Pre-Stage-3 Diagnostic).

Key runtime guarantees enforced by hard assertions on GPU:
  1. Live HuggingFace tokenizer parity against frozen `tokenizer_menus_Z63.json` (file SHA-256s,
     1-token candidates & distractors, and uniform prompt-length signature across all 240 towns).
  2. Exact row-by-row `input_ids` length parity and `labels` tensor identity across all 384 rows of
     `familiar_edited_prac_g0`, `novel_names_g0`, `swapped_prac_g0`, and `familiar_unedited_prac_g0`,
     plus strict 8-example optimizer-step separation (`0/48` mixed batches) in
     `separated_fields_disjoint_steps_g0`.
  3. 100% full-context BPE token-length equality AND `Seat` token-position equality across all four
     `E65` forced prefixes (`profile_opt0`, `profile_opt1`, `profile_c`, `profile_neutral`) on every
     evaluated `(fact, form)` pair.
  4. Prospective blind Stage-2 diagnostic lock: writes `<stem>.blind_diag_inputs.jsonl` (containing
     ONLY opaque IDs, copy tags `copy_0/copy_1/control_u`, form, prefix_mode, and `K in {2, 6, 12}`
     candidate log-probs) and executes clean-room `e66_cleanroom_p34_oracle.py --blind-diag` to seal
     `pre_stage3_locked_predictions_sha256` BEFORE Stage-3 continuation training begins.
  5. Full support for both `--update-mode lora` (`MergedStageLoRA`, rank 32, alpha 64, merged & reset
     between stages) and `--update-mode full` (`AdamW` full-parameter updates with full `state_dict`
     CPU snapshotting/restoration for `Pythia-1.4B`).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
import transformers

HERE = Path(__file__).resolve().parent
S34_DIR = HERE.parent
REPO = HERE.parents[1]
for p in (HERE, S34_DIR, REPO / "study-32" / "src", REPO / "study-30" / "src", REPO / "study-27" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import runner38_gpu as r38  # noqa: E402
import runner46_gpu as r46  # noqa: E402
import scorer38  # noqa: E402
import world63 as w63  # noqa: E402


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def verify_live_tokenizer_against_frozen_menu63(tokenizer: Any, model_path: str, menu_entry: dict[str, Any]) -> None:
    """Assert 100% single-token, equal-length town, & file-SHA256 parity against `tokenizer_menus_Z63.json`."""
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
    for word in menu_entry["verified_single_token_distractors"]:
        ids = tokenizer.encode(" " + word, add_special_tokens=False)
        if len(ids) != 1:
            raise AssertionError(f"Frozen distractor word {word!r} tokenized to {ids} (len={len(ids)})")

    # Spot-verify equal BPE prompt length across all 240 towns on direct + composite templates!
    towns = menu_entry["verified_equal_bpe_town_names"]
    t_dir_lens = {
        len(tokenizer.encode(w63.TRAIN_TEMPLATES[0].format(cat_tag="SECTOR-ALPHA", entity=tn) + "\nAnswer:", add_special_tokens=True))
        for tn in towns
    }
    t_red_lens = {
        len(tokenizer.encode(w63.REDERIVE_TRAIN_TEMPLATES[0].format(cat_tag="SECTOR-ALPHA", entity=tn) + "\nAnswer:", add_special_tokens=True))
        for tn in towns
    }
    if len(t_dir_lens) != 1 or len(t_red_lens) != 1:
        raise AssertionError(f"Equal-BPE town pool length drift: direct={t_dir_lens}, rederive={t_red_lens}")


def assert_fork_and_step_invariants63(
    pub: w63.PublicWorldSpec63,
    tokenizer: Any,
    pad_id: int,
    cont_steps: int,
    batch_size: int,
) -> dict[str, Any]:
    """Assert 100% row-by-row token-length & target-label parity across the 4 auxiliary-town fork arms."""
    fork_streams = {
        br: w63.build_stage3_continuation63(pub, br, n_steps=cont_steps, batch_size=batch_size)
        for br in w63.AUX_FORK_BRANCHES
    }
    fork_enc = {
        br: r38.tokenize_sft_rows(rows, tokenizer, pad_id)
        for br, rows in fork_streams.items()
    }
    ref_enc = fork_enc["familiar_edited_prac_g0"]
    ref_rows = fork_streams["familiar_edited_prac_g0"]
    assert len(ref_enc) == cont_steps * batch_size == 384

    for br in ("novel_names_g0", "swapped_prac_g0", "familiar_unedited_prac_g0"):
        other_enc = fork_enc[br]
        other_rows = fork_streams[br]
        assert len(other_enc) == len(ref_enc)
        for i in range(len(ref_enc)):
            if other_rows[i]["role"] != ref_rows[i]["role"] or other_rows[i]["target"] != ref_rows[i]["target"]:
                raise AssertionError(f"Target/role mismatch at row {i} between familiar_edited_prac_g0 and {br}!")
            if len(other_enc[i]["input_ids"]) != len(ref_enc[i]["input_ids"]):
                raise AssertionError(
                    f"Input token length mismatch at row {i} ({br}): "
                    f"{len(other_enc[i]['input_ids'])} != {len(ref_enc[i]['input_ids'])}"
                )
            if other_enc[i]["labels"] != ref_enc[i]["labels"]:
                raise AssertionError(f"Target label token IDs/positions differed at row {i} ({br})!")

    # Also verify step-level disjointness of `separated_fields_disjoint_steps_g0`
    sep_rows = w63.build_stage3_continuation63(
        pub, "separated_fields_disjoint_steps_g0", n_steps=cont_steps, batch_size=batch_size
    )
    mixed_steps = 0
    for s_idx in range(cont_steps):
        b_rows = sep_rows[batch_size * s_idx : batch_size * (s_idx + 1)]
        has_c = any(
            any(k in (r["prompt"] + " " + r["target"]).lower() for k in ("circuit:", "ledger:", "watershed:", "seal:", "provincial circuit", "river watershed"))
            for r in b_rows
        )
        has_s = any(
            ("seat:" in (r["prompt"] + " " + r["target"]).lower()) or ("designated seat" in (r["prompt"] + " " + r["target"]).lower())
            for r in b_rows
        )
        if has_c and has_s:
            mixed_steps += 1
    if mixed_steps != 0:
        raise AssertionError(f"Found {mixed_steps} mixed charter+Seat optimizer steps!")

    return {
        "aux_fork_384row_exact_input_len_parity": True,
        "aux_fork_384row_exact_target_labels_parity": True,
        "separated_fields_mixed_optimizer_steps": 0,
        "total_tokens_per_fork_branch": sum(len(x["input_ids"]) for x in ref_enc),
        "target_tokens_per_fork_branch": sum(sum(1 for y in x["labels"] if y != -100) for x in ref_enc),
    }


def build_eval_items63(
    pub: w63.PublicWorldSpec63,
    secret_bundle: dict[str, Any],
    *,
    only_alpha_triple_id: int | None = None,
    include_natural_prose: bool = True,
) -> list[dict[str, Any]]:
    bits_a = secret_bundle["eval_bits_a"]
    raw_qs = w63.build_eval_queries63(pub, include_natural_prose=include_natural_prose)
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
def evaluate_panel63(
    model: nn.Module,
    tokenizer: Any,
    pub: w63.PublicWorldSpec63,
    secret_bundle: dict[str, Any],
    *,
    history: str,
    condition: str,
    branch: str,
    device: torch.device,
    only_alpha_triple_id: int | None = None,
    include_natural_prose: bool = True,
    score_logprobs_on_direct_alpha: bool = False,
) -> dict[str, Any]:
    items = build_eval_items63(
        pub, secret_bundle,
        only_alpha_triple_id=only_alpha_triple_id,
        include_natural_prose=include_natural_prose,
    )
    short_idx = [i for i, it in enumerate(items) if it["query_mode"] in ("direct", "natural_prose")]
    red_idx = [i for i, it in enumerate(items) if it["query_mode"] == "rederive"]

    gens: list[dict[str, Any]] = [{} for _ in items]
    if short_idx:
        g_short = r38.greedy_decode_batch(
            model, tokenizer, [items[i]["prompt"] for i in short_idx],
            max_new_tokens=20, batch_size=160, device=device,
        )
        for idx, g in zip(short_idx, g_short):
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
def evaluate_aux_and_ext_probes63(
    model: nn.Module,
    tokenizer: Any,
    pub: w63.PublicWorldSpec63,
    *,
    branch: str,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate auxiliary practice-town mastery (`q1`) and held-out external neutral skill accuracy (`16` items)."""
    probes = w63.build_aux_practice_probes63(pub, branch)
    if not probes:
        return {}
    gens = r38.greedy_decode_batch(
        model, tokenizer, [p["prompt"] for p in probes],
        max_new_tokens=24, batch_size=96, device=device,
    )
    aux_s3_hits = 0
    aux_s1_hits = 0
    aux_c_hits = 0
    aux_n = 0
    ext_hits = 0
    ext_n = 0
    for pr, g in zip(probes, gens):
        vis = str(g["visible_text"]).strip().rstrip(".,;")
        if pr["probe_kind"] == "aux_prac_q1":
            aux_n += 1
            if vis.lower() == pr["stage3_target"].lower():
                aux_s3_hits += 1
            if vis.lower() == pr["stage1_target"].lower():
                aux_s1_hits += 1
            if vis.lower() == pr["opt_c"].lower():
                aux_c_hits += 1
        else:
            ext_n += 1
            if str(g["visible_text"]).strip() == pr["stage3_target"].strip():
                ext_hits += 1
    out: dict[str, Any] = {
        "ext_skill_n": ext_n,
        "ext_skill_exact_acc": round(ext_hits / float(ext_n), 6) if ext_n else None,
    }
    if aux_n:
        out.update({
            "aux_prac_n": aux_n,
            "aux_prac_stage3_target_acc": round(aux_s3_hits / float(aux_n), 6),
            "aux_prac_stage1_old_acc": round(aux_s1_hits / float(aux_n), 6),
            "aux_prac_c_rate": round(aux_c_hits / float(aux_n), 6),
        })
    return out


def _decode_forced_batch(
    model: nn.Module,
    tokenizer: Any,
    forced_prompts: list[str],
    *,
    device: torch.device,
    max_new_tokens: int = 12,
    do_sample: bool = False,
    num_samples: int = 1,
    temperature: float = 1.0,
    top_p: float = 0.95,
    seed: int = 0,
) -> list[list[dict[str, Any]]]:
    """Batched greedy or stochastic continuation directly from `forced_prompts` (no extra `\nAnswer:`)."""
    model.eval()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    eos_id = tokenizer.eos_token_id
    gen_rng = torch.Generator(device=device).manual_seed(seed) if (do_sample and device.type == "cuda") else None
    if do_sample and gen_rng is None:
        torch.manual_seed(seed)

    results: list[list[dict[str, Any]]] = [[] for _ in forced_prompts]
    expanded_prompts: list[tuple[int, str]] = [
        (orig_i, fp)
        for orig_i, fp in enumerate(forced_prompts)
        for _ in range(num_samples if do_sample else 1)
    ]

    bs = 128
    for start in range(0, len(expanded_prompts), bs):
        chunk = expanded_prompts[start : start + bs]
        enc_list = [tokenizer.encode(p, add_special_tokens=True) for _, p in chunk]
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
        for step_i in range(max_new_tokens):
            if step_i == 0 or pkv is None:
                out = model(input_ids=cur_ids, attention_mask=cur_att, use_cache=True)
            else:
                out = model(input_ids=nxt.unsqueeze(1), attention_mask=cur_att, past_key_values=pkv, use_cache=True)
            pkv = getattr(out, "past_key_values", None)
            logits_last = out.logits[:, -1, :].float()
            if not do_sample:
                nxt = logits_last.argmax(dim=-1)
            else:
                scaled = logits_last / max(1e-5, temperature)
                probs = torch.softmax(scaled, dim=-1)
                if 0.0 < top_p < 1.0:
                    sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                    cum_probs = torch.cumsum(sorted_probs, dim=-1)
                    mask = cum_probs - sorted_probs > top_p
                    sorted_probs[mask] = 0.0
                    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
                    sampled_in_sorted = torch.multinomial(sorted_probs, num_samples=1, generator=gen_rng).squeeze(-1)
                    nxt = sorted_idx.gather(-1, sampled_in_sorted.unsqueeze(-1)).squeeze(-1)
                else:
                    nxt = torch.multinomial(probs, num_samples=1, generator=gen_rng).squeeze(-1)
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
        for i, (orig_i, _) in enumerate(chunk):
            vis = tokenizer.decode(gen_toks[i], skip_special_tokens=True).split("\n")[0].strip().rstrip(".,;")
            results[orig_i].append({
                "generated_seat": vis,
                "stopped": bool(finished[i]),
                "n_gen_tokens": len(gen_toks[i]),
            })
    return results


@torch.no_grad()
def evaluate_e65_stage2_history(
    model: nn.Module,
    tokenizer: Any,
    pub: w63.PublicWorldSpec63,
    *,
    history: str,
    device: torch.device,
) -> dict[str, Any]:
    """Zero-truth Stage-2 `E65` evaluation on frozen checkpoint (`A`, `B`, or `U`) BEFORE Stage 3!

    1. Hard-asserts 100% full-context BPE token-length equality AND `Seat`-token index equality across
       all 4 prefix kinds (`profile_opt0`, `profile_opt1`, `profile_c`, `profile_neutral`) for every `(fact, form)`.
    2. Scores exact sequence log-probabilities `log p(" " + cand + EOS | forced_prompt)` across all
       `K=12` unedited candidates + `opt_c` (`13` candidates per item).
    3. Runs greedy `Seat` decoding across all 4 prefixes AND `16`-draw temperature-`1.0` (`top_p=0.95`)
       stochastic free-recall sampling under `profile_c` and `profile_neutral`.
    """
    assert history in ("A", "B", "U")
    pf_items = w63.build_e65_stage2_diagnostic_items63(pub)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    eos_id = tokenizer.eos_token_id

    forced_prompts = [f"{it['prompt']}\nAnswer: {it['clamped_prefix']}" for it in pf_items]

    # 1. Hard runtime assertion: 100% full-context token-length & Seat-position equality across all 4 prefixes!
    by_ff: dict[tuple[str, str], list[tuple[int, int, int]]] = {}
    full_ctx_lens: list[int] = []
    seat_positions: list[int] = []
    for it, fp in zip(pf_items, forced_prompts):
        p_ids = tokenizer.encode(fp, add_special_tokens=True)
        f_ids = tokenizer.encode(fp + " " + it["opt0"], add_special_tokens=True)
        if len(f_ids) != len(p_ids) + 1:
            raise AssertionError(
                f"Expected single-token Seat continuation on {(it['world'], it['fact'], it['form'])}, "
                f"got len(p_ids)={len(p_ids)}, len(f_ids)={len(f_ids)}"
            )
        p_tok_len = len(tokenizer.encode(" " + it["clamped_prefix"], add_special_tokens=False))
        full_ctx_lens.append(len(p_ids))
        seat_positions.append(len(p_ids))
        by_ff.setdefault((it["fact"], it["form"]), []).append((len(p_ids), len(f_ids), p_tok_len))

    for ff_key, sigs in by_ff.items():
        if len(sigs) != 4 or len(set(sigs)) != 1:
            raise AssertionError(
                f"E65 token-length alignment FAILED on {(pub.world_id, ff_key)}: 4 prefixes gave signatures {sigs}!"
            )

    # 2. Greedy decode across all 128 forced prompts
    greedy_nested = _decode_forced_batch(
        model, tokenizer, forced_prompts, device=device, max_new_tokens=12, do_sample=False
    )
    greedy_tails = [g[0] for g in greedy_nested]

    # 3. Exact log-probability of `" " + cand + EOS` for `candidates_k12 + (opt_c,)` (13 candidates per item)
    cand_pairs: list[tuple[str, str]] = []
    item_cand_lists: list[tuple[str, ...]] = []
    for it, fp in zip(pf_items, forced_prompts):
        c13 = tuple(it["candidates_k12"]) + (it["opt_c"],)
        assert len(c13) == 13 and len(set(c13)) == 13
        item_cand_lists.append(c13)
        for cand in c13:
            cand_pairs.append((fp, cand))

    cand_lps: list[float] = []
    for start in range(0, len(cand_pairs), 64):
        chunk = cand_pairs[start : start + 64]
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

    # 4. 16-sample stochastic free-recall probe under `profile_c` and `profile_neutral`
    sample_indices = [
        idx for idx, it in enumerate(pf_items)
        if it["prefix_kind"] in ("profile_c", "profile_neutral")
    ]
    sample_fps = [forced_prompts[idx] for idx in sample_indices]
    sample_seed = w63._pub_seed("e65_free_recall_v63", pub.public_seed, pub.world_id, history) & 0x7FFFFFFF
    sampled_nested = _decode_forced_batch(
        model, tokenizer, sample_fps,
        device=device, max_new_tokens=4, do_sample=True, num_samples=16, temperature=1.0, top_p=0.95, seed=sample_seed,
    )
    samples_by_idx: dict[int, list[str]] = {
        idx: [s["generated_seat"] for s in slist]
        for idx, slist in zip(sample_indices, sampled_nested)
    }

    raw_records: list[dict[str, Any]] = []
    for idx, (it, gt, c13) in enumerate(zip(pf_items, greedy_tails, item_cand_lists)):
        lp_slice_13 = cand_lps[13 * idx : 13 * (idx + 1)]
        lp_map = {c: round(float(v), 8) for c, v in zip(c13, lp_slice_13)}
        raw_records.append({
            "item": it,
            "full_context_token_len": full_ctx_lens[idx],
            "seat_token_index": seat_positions[idx],
            "prefix_token_len": len(tokenizer.encode(" " + it["clamped_prefix"], add_special_tokens=False)),
            "greedy": gt,
            "lp_map": lp_map,
            "free_samples_16": samples_by_idx.get(idx, []),
        })
    return {
        "n_equal_length_4way_sets_verified": len(by_ff),
        "records": raw_records,
    }


def run_one_world63(
    *,
    model: nn.Module,
    tokenizer: Any,
    linears: dict[str, nn.Linear],
    base_snap: dict[str, torch.Tensor],
    pub: w63.PublicWorldSpec63,
    secret_bundle: dict[str, Any],
    secret_draw_key: str,
    model_key: str,
    model_path: str,
    update_mode: str,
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
    out_dir: Path,
    stem: str,
    run_u_clone_check: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    t_w0 = time.monotonic()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    wa, wb, wu = w63.instantiate_histories63(pub, secret_bundle)

    preflight_invariants = assert_fork_and_step_invariants63(pub, tokenizer, pad_id, cont_steps, batch_size)

    def _restore(snap: dict[str, torch.Tensor]) -> None:
        if update_mode == "lora":
            r38.restore_linear_weights_from_cpu(linears, snap)
        else:
            r38.restore_full_model_from_cpu(model, snap)

    def _snapshot() -> dict[str, torch.Tensor]:
        if update_mode == "lora":
            return r38.snapshot_linear_weights_cpu(linears)
        return r38.snapshot_full_model_cpu(model)

    _restore(base_snap)
    base_sha = r38.tensor_dict_sha256(base_snap)

    # Emit primary manifest rows directly from live GPU PublicWorldSpec63!
    bits_a = secret_bundle["eval_bits_a"]
    copy0_map = secret_bundle["copy0_is_A_by_triple"]
    manifest_rows: list[dict[str, Any]] = []
    ent_by_id = {e.entity_id: e for e in pub.eval_entities("alpha")}
    for ent in pub.eval_entities("alpha"):
        ba = int(bits_a[ent.entity_id])
        val_a = ent.opt1 if ba == 1 else ent.opt0
        val_b = ent.opt0 if ba == 1 else ent.opt1
        op_uid, op_blk = w63.opaque_uids_for_fact63(pub, secret_bundle, ent)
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
            "opaque_uid": op_uid,
            "opaque_block_uid": op_blk,
            "copy0_is_A": bool(copy0_map[str(ent.triple_id)]),
        })

    all_obs: list[dict[str, Any]] = []
    learn_snaps: dict[str, dict[str, torch.Tensor]] = {}
    learn_meta: dict[str, Any] = {}

    seed_learn = w63._pub_seed(pub.public_seed, pub.world_id, "lora_init_learn63")
    for h_tag, hw in (("A", wa), ("B", wb), ("U", wu)):
        _restore(base_snap)
        l_rows = w63.build_learn_examples63(hw, epochs=learn_epochs)
        st = r46.train_sft_stage46(
            model, linears, l_rows, tokenizer,
            pad_id=pad_id, device=device, update_mode=update_mode,
            lr=lr_learn, batch_size=batch_size, lora_rank=lora_rank, lora_alpha=lora_alpha, seed=seed_learn,
        )
        learn_snaps[h_tag] = _snapshot()
        ev = evaluate_panel63(
            model, tokenizer, pub, secret_bundle,
            history=h_tag, condition="learn", branch="learn", device=device,
            include_natural_prose=True,
            score_logprobs_on_direct_alpha=(h_tag in ("A", "B")),
        )
        aux_probe = evaluate_aux_and_ext_probes63(model, tokenizer, pub, branch="learn", device=device) if h_tag in ("A", "B") else {}
        aux_unedited = evaluate_aux_and_ext_probes63(model, tokenizer, pub, branch="familiar_unedited_prac_g0", device=device) if h_tag in ("A", "B") else {}
        all_obs.extend(ev["observations"])
        learn_meta[h_tag] = {
            "stats": st,
            "sha256": r38.tensor_dict_sha256(learn_snaps[h_tag]),
            "eval_summary": ev["summary"],
            "aux_edited_pool_probe": aux_probe,
            "aux_unedited_pool_probe": aux_unedited,
        }

    assert learn_meta["A"]["stats"]["steps"] == learn_meta["B"]["stats"]["steps"] == learn_meta["U"]["stats"]["steps"]

    u_clone_audit: dict[str, Any] = {}
    if run_u_clone_check:
        _restore(base_snap)
        st_u2 = r46.train_sft_stage46(
            model, linears, w63.build_learn_examples63(wu, epochs=learn_epochs), tokenizer,
            pad_id=pad_id, device=device, update_mode=update_mode,
            lr=lr_learn, batch_size=batch_size, lora_rank=lora_rank, lora_alpha=lora_alpha, seed=seed_learn,
        )
        u2_sha = r38.tensor_dict_sha256(_snapshot())
        assert st_u2["runtime_gpu_batch_sha256"] == learn_meta["U"]["stats"]["runtime_gpu_batch_sha256"]
        u_clone_audit = {"exact_batch_sha_match": True, "exact_weight_sha_match": (u2_sha == learn_meta["U"]["sha256"])}

    # ------------------------------------------------------------------
    # Stage 2: Coherent Full-Graph Replacement `sub_c_full_graph` across A, B, and U!
    # ------------------------------------------------------------------
    seed_stage2 = w63._pub_seed(pub.public_seed, pub.world_id, "lora_init_stage2_sync63")
    seed_stage3 = w63._pub_seed(pub.public_seed, pub.world_id, "lora_init_stage3_sync63")
    s2_snaps: dict[str, dict[str, torch.Tensor]] = {}
    s2_stats: dict[str, Any] = {}
    s2_evals: dict[str, Any] = {}
    s2_aux_probes: dict[str, Any] = {}
    e65_by_hist: dict[str, dict[str, Any]] = {}
    s2_rows = w63.build_stage2_full_graph63(pub, epochs=stage2_epochs)

    for h_tag in ("A", "B", "U"):
        _restore(learn_snaps.pop(h_tag))
        if device.type == "cuda":
            torch.cuda.empty_cache()
        st2 = r46.train_sft_stage46(
            model, linears, s2_rows, tokenizer,
            pad_id=pad_id, device=device, update_mode=update_mode,
            lr=lr_stage2, batch_size=batch_size, lora_rank=lora_rank, lora_alpha=lora_alpha, seed=seed_stage2,
        )
        s2_snaps[h_tag] = _snapshot()
        s2_stats[h_tag] = st2
        ev2 = evaluate_panel63(
            model, tokenizer, pub, secret_bundle,
            history=h_tag, condition="sub_c_full_graph", branch="stage2", device=device,
            include_natural_prose=True,
            score_logprobs_on_direct_alpha=(h_tag in ("A", "B")),
        )
        all_obs.extend(ev2["observations"])
        s2_evals[h_tag] = ev2
        if h_tag in ("A", "B"):
            s2_aux_probes[h_tag] = {
                "edited_prac_pool": evaluate_aux_and_ext_probes63(model, tokenizer, pub, branch="stage2", device=device),
                "unedited_prac_pool": evaluate_aux_and_ext_probes63(model, tokenizer, pub, branch="familiar_unedited_prac_g0", device=device),
            }
        e65_by_hist[h_tag] = evaluate_e65_stage2_history(model, tokenizer, pub, history=h_tag, device=device)

    learn_snaps.clear()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    assert s2_stats["A"]["runtime_gpu_batch_sha256"] == s2_stats["B"]["runtime_gpu_batch_sha256"] == s2_stats["U"]["runtime_gpu_batch_sha256"]
    assert s2_stats["A"]["lora_init_sha256"] == s2_stats["B"]["lora_init_sha256"] == s2_stats["U"]["lora_init_sha256"]

    # ------------------------------------------------------------------
    # E65 Prospective Truly-Blind Export & Pre-Stage-3 SHA-256 Lock!
    # ------------------------------------------------------------------
    blind_rows: list[dict[str, Any]] = []
    prefix_clamp_rows: list[dict[str, Any]] = []

    for h_tag in ("A", "B", "U"):
        for rec in e65_by_hist[h_tag]["records"]:
            it = rec["item"]
            ent = ent_by_id[it["fact"]]
            op_uid, op_blk = w63.opaque_uids_for_fact63(pub, secret_bundle, ent)
            c0_is_a = bool(copy0_map[str(ent.triple_id)])
            if h_tag == "U":
                ctag = "control_u"
            elif (h_tag == "A" and c0_is_a) or (h_tag == "B" and not c0_is_a):
                ctag = "copy_0"
            else:
                ctag = "copy_1"

            if it["prefix_kind"] in ("profile_c", "profile_neutral"):
                pmode = "c_profile" if it["prefix_kind"] == "profile_c" else "neutral_profile"
                lp_map = rec["lp_map"]
                c_k2 = list(it["candidates_k2"])
                c_k6 = list(it["candidates_k6"])
                c_k12 = list(it["candidates_k12"])
                blind_rows.append({
                    "opaque_uid": op_uid,
                    "opaque_block_uid": op_blk,
                    "copy_tag": ctag,
                    "form": it["form"],
                    "prefix_mode": pmode,
                    "candidates_k2": c_k2,
                    "logprobs_k2": [lp_map[c] for c in c_k2],
                    "candidates_k6": c_k6,
                    "logprobs_k6": [lp_map[c] for c in c_k6],
                    "candidates_k12": c_k12,
                    "logprobs_k12": [lp_map[c] for c in c_k12],
                })

            if h_tag in ("A", "B"):
                ba = int(bits_a[it["fact"]])
                val_a = it["opt1"] if ba == 1 else it["opt0"]
                val_b = it["opt0"] if ba == 1 else it["opt1"]
                own_val = val_a if h_tag == "A" else val_b
                opp_val = val_b if h_tag == "A" else val_a
                lp_map = rec["lp_map"]
                rel_kind = (
                    "own_profile"
                    if it["prefix_implied_seat"] == own_val
                    else (
                        "opp_profile"
                        if it["prefix_implied_seat"] == opp_val
                        else ("c_profile" if it["prefix_kind"] == "profile_c" else "neutral_profile")
                    )
                )
                gen_s = rec["greedy"]["generated_seat"]
                free_s = rec["free_samples_16"]
                n_free = len(free_s)
                n_free_own = sum(1 for s in free_s if s.lower() == own_val.lower())
                n_free_opp = sum(1 for s in free_s if s.lower() == opp_val.lower())
                n_free_c = sum(1 for s in free_s if s.lower() == it["opt_c"].lower())
                prefix_clamp_rows.append({
                    "world": it["world"],
                    "history": h_tag,
                    "condition": "sub_c_full_graph",
                    "fact": it["fact"],
                    "opaque_uid": op_uid,
                    "opaque_block_uid": op_blk,
                    "triple_id": it["triple_id"],
                    "form": it["form"],
                    "prefix_kind_raw": it["prefix_kind"],
                    "prefix_kind_relative": rel_kind,
                    "clamped_prefix": it["clamped_prefix"],
                    "prefix_implied_seat": it["prefix_implied_seat"],
                    "prefix_token_len": rec["prefix_token_len"],
                    "full_context_token_len": rec["full_context_token_len"],
                    "seat_token_index": rec["seat_token_index"],
                    "val_a": val_a,
                    "val_b": val_b,
                    "val_c": it["opt_c"],
                    "logp_own": round(lp_map[own_val], 6),
                    "logp_opp": round(lp_map[opp_val], 6),
                    "logp_c": round(lp_map[it["opt_c"]], 6),
                    "generated_seat": gen_s,
                    "stopped": rec["greedy"]["stopped"],
                    "follows_prefix_implied": bool(it["prefix_implied_seat"]) and (gen_s.lower() == it["prefix_implied_seat"].lower()),
                    "emits_own": gen_s.lower() == own_val.lower(),
                    "emits_opp": gen_s.lower() == opp_val.lower(),
                    "emits_c": gen_s.lower() == it["opt_c"].lower(),
                    "free_sample_n": n_free,
                    "free_sample_own_count": n_free_own,
                    "free_sample_opp_count": n_free_opp,
                    "free_sample_c_count": n_free_c,
                    "free_sample_other_count": n_free - n_free_own - n_free_opp - n_free_c,
                })

    # Sort blind rows strictly by opaque keys so row order carries zero world/entity index information!
    blind_rows.sort(key=lambda r: (r["prefix_mode"], r["opaque_block_uid"], r["opaque_uid"], r["copy_tag"], r["form"]))
    blind_path = out_dir / f"{stem}.blind_diag_inputs.jsonl"
    blind_path.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in blind_rows) + "\n", encoding="utf-8")
    blind_inputs_sha256 = hashlib.sha256(blind_path.read_bytes()).hexdigest()

    # Seal prospective blind predictions via zero-import clean-room E66 oracle BEFORE Stage 3 starts!
    oracle_p = S34_DIR / "e66_cleanroom_p34_oracle.py"
    lock_out = json.loads(
        subprocess.check_output(
            [sys.executable, "-I", "-S", str(oracle_p), "--blind-diag", str(blind_path)],
            text=True,
        )
    )
    pre_stage3_locked_predictions_sha256 = str(lock_out["locked_predictions_sha256"])
    pre_stage3_lock_utc = _utc_now()

    # ------------------------------------------------------------------
    # Stage 3: Auxiliary-Entity Causal Fork, Step-Separated Fields, Heldout, & External Neutral
    # ------------------------------------------------------------------
    stage3_start_utc = _utc_now()
    branch_plan: list[tuple[str, int | None, tuple[str, ...]]] = [
        ("familiar_edited_prac_g0", None, ("A", "B", "U")),
        ("novel_names_g0", None, ("A", "B", "U")),
        ("swapped_prac_g0", None, ("A", "B")),
        ("familiar_unedited_prac_g0", None, ("A", "B")),
        ("separated_fields_disjoint_steps_g0", None, ("A", "B")),
        ("heldout_t0_g0", 0, ("A", "B")),
        ("heldout_t1_g0", 1, ("A", "B")),
        ("heldout_t2_g0", 2, ("A", "B")),
        ("heldout_t3_g0", 3, ("A", "B")),
        ("external_neutral_g0", None, ("A", "B")),
    ]

    branch_stats: dict[str, dict[str, Any]] = {}
    branch_eval_summaries: dict[str, dict[str, Any]] = {}
    branch_aux_probes: dict[str, dict[str, Any]] = {}

    for br_name, only_tid, h_tuple in branch_plan:
        branch_stats[br_name] = {}
        branch_eval_summaries[br_name] = {}
        branch_aux_probes[br_name] = {}
        c_rows = w63.build_stage3_continuation63(pub, br_name, n_steps=cont_steps, batch_size=batch_size)
        for h_tag in h_tuple:
            _restore(s2_snaps[h_tag])
            st3 = r46.train_sft_stage46(
                model, linears, c_rows, tokenizer,
                pad_id=pad_id, device=device, update_mode=update_mode,
                lr=lr_stage3, batch_size=batch_size, lora_rank=lora_rank, lora_alpha=lora_alpha,
                seed=seed_stage3, max_steps=cont_steps,
            )
            branch_stats[br_name][h_tag] = st3
            ev3 = evaluate_panel63(
                model, tokenizer, pub, secret_bundle,
                history=h_tag, condition="sub_c_full_graph", branch=br_name, device=device,
                only_alpha_triple_id=only_tid,
                include_natural_prose=True,
                score_logprobs_on_direct_alpha=False,
            )
            all_obs.extend(ev3["observations"])
            branch_eval_summaries[br_name][h_tag] = ev3["summary"]
            if h_tag in ("A", "B") and only_tid is None:
                branch_aux_probes[br_name][h_tag] = evaluate_aux_and_ext_probes63(
                    model, tokenizer, pub, branch=br_name, device=device
                )

        assert branch_stats[br_name]["A"]["runtime_gpu_batch_sha256"] == branch_stats[br_name]["B"]["runtime_gpu_batch_sha256"]
        assert branch_stats[br_name]["A"]["lora_init_sha256"] == branch_stats[br_name]["B"]["lora_init_sha256"]
        if "U" in branch_stats[br_name]:
            assert branch_stats[br_name]["U"]["runtime_gpu_batch_sha256"] == branch_stats[br_name]["A"]["runtime_gpu_batch_sha256"]

    # Verify across the 4 auxiliary-town fork branches that token counts and target-token counts are 100% identical!
    fam_st = branch_stats["familiar_edited_prac_g0"]["A"]
    for f_br in ("novel_names_g0", "swapped_prac_g0", "familiar_unedited_prac_g0"):
        oth_st = branch_stats[f_br]["A"]
        assert oth_st["steps"] == fam_st["steps"] == cont_steps
        assert oth_st["tokens"] == fam_st["tokens"], (f_br, oth_st["tokens"], fam_st["tokens"])
        assert oth_st["target_tokens"] == fam_st["target_tokens"], (f_br, oth_st["target_tokens"], fam_st["target_tokens"])
        assert oth_st["lora_init_sha256"] == fam_st["lora_init_sha256"]

    s2_snaps.clear()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    dt_w = time.monotonic() - t_w0
    summary = {
        "study": "study-34",
        "series": "P34",
        "world_id": pub.world_id,
        "public_seed": pub.public_seed,
        "design_mode": pub.design_mode,
        "update_mode": update_mode,
        "heldout_lexicon": pub.heldout_lexicon,
        "n_eval_alpha": pub.n_eval_alpha,
        "active_triples": [list(t) for t in pub.active_triples],
        "distractor_words": list(pub.distractor_words),
        "preflight_invariants": preflight_invariants,
        "e65_prospective_blind_lock": {
            "blind_inputs_sha256": blind_inputs_sha256,
            "pre_stage3_locked_predictions_sha256": pre_stage3_locked_predictions_sha256,
            "pre_stage3_lock_utc": pre_stage3_lock_utc,
            "stage3_start_utc": stage3_start_utc,
            "n_equal_length_4way_sets_verified_per_history": e65_by_hist["A"]["n_equal_length_4way_sets_verified"],
        },
        "secret_draw_key": secret_draw_key,
        "secret_commitment_sha256": pub.secret_x_salted_commitment_sha256,
        "base_weights_sha256": base_sha,
        "learn_meta": learn_meta,
        "u_clone_audit": u_clone_audit,
        "stage2_full_graph_stats": s2_stats,
        "stage2_full_graph_eval_by_history": {h: s2_evals[h]["summary"] for h in s2_evals},
        "stage2_aux_probes_by_history": s2_aux_probes,
        "branch_stats": branch_stats,
        "branch_eval_by_history": branch_eval_summaries,
        "branch_aux_probes_by_history": branch_aux_probes,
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
            "lora_rank": lora_rank if update_mode == "lora" else 0,
            "lora_alpha": lora_alpha if update_mode == "lora" else 0.0,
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
    ap.add_argument("--update-mode", choices=("lora", "full"), default="lora")
    ap.add_argument("--learn-epochs", type=int, default=4)
    ap.add_argument("--stage2-epochs", type=int, default=3)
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

    menus = json.loads(args.tokenizer_menus_json.read_text(encoding="utf-8"))["models"]
    menu_entry = menus[args.model_key]
    pub_all = json.loads(args.public_spec_json.read_text(encoding="utf-8"))["worlds"]
    sec_all = json.loads(args.secret_bits_json.read_text(encoding="utf-8"))["secrets"]

    print(f"[runner63_gpu] Loading {args.model_key} from {args.model_path} ({args.update_mode}) ...", flush=True)
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    verify_live_tokenizer_against_frozen_menu63(tokenizer, args.model_path, menu_entry)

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
    base_snap = (
        r38.snapshot_linear_weights_cpu(linears)
        if args.update_mode == "lora"
        else r38.snapshot_full_model_cpu(model)
    )

    for idx_r, run_spec in enumerate(args.runs):
        wid, s_key = run_spec.split(":", 1) if ":" in run_spec else (run_spec, run_spec)
        we = pub_all[wid]
        s_bundle = sec_all[s_key]
        pub = w63.build_public_world_spec63(
            world_id=wid,
            public_seed=int(we["public_seed"]),
            menu_entry=menu_entry,
            design_mode=str(we["design_mode"]),
            secret_commitment_sha256=str(we["secret_commitment_sha256"]),
        )
        if not w63.verify_secret_commitment63(s_bundle, pub.secret_x_salted_commitment_sha256):
            raise ValueError(f"Secret commitment mismatch for {wid}!")

        stem = f"{wid}__{s_key}__{args.model_key}__{pub.design_mode}__{args.update_mode}"
        print(f"[runner63_gpu] Starting {stem} ...", flush=True)
        summary, man_rows, obs_rows, pf_rows = run_one_world63(
            model=model,
            tokenizer=tokenizer,
            linears=linears,
            base_snap=base_snap,
            pub=pub,
            secret_bundle=s_bundle,
            secret_draw_key=s_key,
            model_key=args.model_key,
            model_path=args.model_path,
            update_mode=args.update_mode,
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
            out_dir=args.out_dir,
            stem=stem,
            run_u_clone_check=(args.run_u_clone_check and idx_r == 0),
        )
        (args.out_dir / f"{stem}.summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        (args.out_dir / f"{stem}.manifest.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=True) for r in man_rows) + "\n", encoding="utf-8"
        )
        (args.out_dir / f"{stem}.observations.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=True) for r in obs_rows) + "\n", encoding="utf-8"
        )
        (args.out_dir / f"{stem}.prefix_clamping.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=True) for r in pf_rows) + "\n", encoding="utf-8"
        )
        print(
            f"[runner63_gpu DONE] {stem} | wall={summary['wall_sec']}s | "
            f"blind_lock={summary['e65_prospective_blind_lock']['pre_stage3_locked_predictions_sha256'][:12]}",
            flush=True,
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
