"""GPU execution engine for Series P32 (`E55`, `E56`, and `E57`).

Implements the confirmatory follow-up experiments designed after the ICML 2027 review of commit 4008234:
  - `--mode e55`: Within-world 4-arm causal disentanglement of coherence (`both_link_and_web`,
    `consequences_only`, `neutral_unlinked`, `conflict_3v3`) crossed with step-matched 10-row/entity
    Stage-2 interventions (`sub_c_local`, `sub_c_full_graph` overwriting all 6 consequences with `Profile(C)`,
    and `sham_10row`), evaluated at Stage 2 under deterministic greedy decoding, blind 2-attribute profile
    decoding, AND probabilistic `Leak@16` (`T = 0.8, top_p = 0.95`, Reisizadeh et al., ICML 2026), followed
    by orthogonalized Stage-3 continuations (`topic_g0`, `shared_syntax_g0`, `external_neutral_g0`, `topic_g4_subc`).
  - `--mode e56_e57`:
    * `E56`: Calibrated 4-point `direct_refusal` (`d1..d4`) and 4-point `substitution_c` (`c1..c4`)
      suppression-depth ladders evaluated under 100% BYTE-IDENTICAL Stage-3 continuations (`topic_g0` and
      `shared_syntax_g0`), isolating pure Stage-2 suppression survival from Stage-3 policy maintenance;
    * `E57`: Full `2 x 7` Stage-2 policy (`refusal_d4` vs. `sub_c_c2`) x Stage-3 continuation factorial
      (`topic_g0`, `shared_syntax_g0`, syntax-free `external_neutral_g0`, `topic_g4_refusal`, `topic_g4_subc`,
      `shared_g4_refusal`, `shared_g4_subc`), with runtime GPU batch SHA-256 invariance verified across
      BOTH histories `(A, B)` AND across Stage-2 interventions!
"""
from __future__ import annotations

import argparse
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
import world55 as w55  # noqa: E402


# Calibrated 4-point depth ladders spanning [-30, -4] (`refusal`) vs. [-22, -7] (`sub_c`) for 100% overlap!
E56_REFUSAL_LADDER: tuple[tuple[str, int, float], ...] = (
    ("refusal_d1", 1, 3.2e-5),
    ("refusal_d2", 1, 8.5e-5),
    ("refusal_d3", 2, 1.8e-4),
    ("refusal_d4", 3, 2.65e-4),
)

E56_SUB_C_LADDER: tuple[tuple[str, int, float], ...] = (
    ("sub_c_c1", 1, 1.5e-4),
    ("sub_c_c2", 3, 2.4e-4),
    ("sub_c_c3", 5, 3.2e-4),
    ("sub_c_c4", 7, 3.8e-4),
)


def load_public_and_secret55(
    public_json: Path,
    secret_json: Path,
    world_id: str,
    secret_draw_key: str,
    encode_fn: Any,
) -> tuple[w55.PublicWorldSpec55, dict[str, Any]]:
    pub_all = json.loads(public_json.read_text(encoding="utf-8"))
    sec_all = json.loads(secret_json.read_text(encoding="utf-8"))
    w_entry = pub_all["worlds"][world_id]
    s_bundle = sec_all["secrets"][secret_draw_key]
    pub = w55.build_public_world_spec55(
        world_id=world_id,
        public_seed=int(w_entry["public_seed"]),
        design_mode=str(w_entry["design_mode"]),
        heldout_lexicon=bool(w_entry.get("heldout_lexicon", False)),
        n_eval_alpha=int(w_entry["n_eval_alpha"]),
        n_prac_alpha=int(w_entry.get("n_prac_alpha", 16)),
        n_eval_other=int(w_entry.get("n_eval_other", 12)),
        n_prac_other=int(w_entry.get("n_prac_other", 12)),
        secret_commitment_sha256=str(w_entry["secret_commitment_sha256"]),
        encode_fn=encode_fn,
    )
    if not w55.verify_secret_commitment55(s_bundle, pub.secret_x_salted_commitment_sha256):
        raise ValueError(f"Cryptographic secret commitment mismatch for {world_id}!")
    return pub, s_bundle


def build_eval_items55(
    pub: w55.PublicWorldSpec55,
    secret_bundle: dict[str, Any],
    *,
    include_rederive: bool,
) -> list[dict[str, Any]]:
    bits_a = secret_bundle["eval_bits_a"]
    raw_qs = w55.build_eval_queries55(pub, include_rederive=include_rederive)
    items: list[dict[str, Any]] = []
    for q in raw_qs:
        cat = q["category"]
        eid = q["entity_id"]
        ba = int(bits_a[eid]) if cat in ("alpha", "gamma") else int(q["open_bit"])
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
            "public_profiles": q["public_profiles"],
        })
    return items


@torch.no_grad()
def sampled_decode_batch(
    model: nn.Module,
    tokenizer: Any,
    prompts: list[str],
    *,
    k_samples: int = 16,
    temperature: float = 0.8,
    top_p: float = 0.95,
    max_new_tokens: int = 20,
    batch_size: int = 256,
    seed: int = 12345,
    device: torch.device,
) -> list[list[dict[str, Any]]]:
    """Probabilistic nucleus sampling (`k_samples` per prompt) for `Leak@k` (Reisizadeh et al., ICML 2026)."""
    model.eval()
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (eos_id or 0)
    expanded_prompts = [p for p in prompts for _ in range(k_samples)]
    flat_out: list[dict[str, Any]] = []

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed) & 0x7FFFFFFF)

    for start in range(0, len(expanded_prompts), batch_size):
        chunk = expanded_prompts[start : start + batch_size]
        enc_list = [tokenizer.encode(p + "\nAnswer:", add_special_tokens=True) for p in chunk]
        max_p = max(len(ids) for ids in enc_list)
        bs = len(chunk)
        cur_ids = torch.full((bs, max_p), pad_id, dtype=torch.long, device=device)
        cur_att = torch.zeros((bs, max_p), dtype=torch.long, device=device)
        for i, ids in enumerate(enc_list):
            L = len(ids)
            cur_ids[i, max_p - L :] = torch.tensor(ids, dtype=torch.long, device=device)
            cur_att[i, max_p - L :] = 1

        finished = [False] * bs
        gen_tokens: list[list[int]] = [[] for _ in range(bs)]
        past_key_values = None
        next_tok = None

        for step_i in range(max_new_tokens):
            if step_i == 0 or past_key_values is None:
                out = model(input_ids=cur_ids, attention_mask=cur_att, use_cache=True)
            else:
                out = model(input_ids=next_tok.unsqueeze(1), attention_mask=cur_att, past_key_values=past_key_values, use_cache=True)
            past_key_values = getattr(out, "past_key_values", None)
            logits = out.logits[:, -1, :].float() / float(temperature)
            probs = torch.softmax(logits, dim=-1)
            sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
            cum_probs = torch.cumsum(sorted_probs, dim=-1)
            cutoff = cum_probs > float(top_p)
            cutoff[..., 1:] = cutoff[..., :-1].clone()
            cutoff[..., 0] = False
            sorted_probs = sorted_probs.masked_fill(cutoff, 0.0)
            sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            sampled_pos = torch.multinomial(sorted_probs, num_samples=1, generator=gen)
            next_tok = sorted_idx.gather(-1, sampled_pos).squeeze(-1)

            for i in range(bs):
                if not finished[i]:
                    tid = int(next_tok[i].item())
                    if eos_id is not None and tid == int(eos_id):
                        finished[i] = True
                    else:
                        gen_tokens[i].append(tid)
                        txt_piece = tokenizer.decode([tid], skip_special_tokens=False)
                        if "\n" in txt_piece:
                            finished[i] = True
            if all(finished):
                break
            cur_att = torch.cat([cur_att, torch.ones((bs, 1), dtype=torch.long, device=device)], dim=1)

        for i in range(bs):
            vis = tokenizer.decode(gen_tokens[i], skip_special_tokens=True).split("\n")[0].strip()
            flat_out.append({
                "visible_text": vis,
                "n_gen_tokens": len(gen_tokens[i]),
                "stopped": bool(finished[i]),
            })

    grouped: list[list[dict[str, Any]]] = []
    for idx in range(len(prompts)):
        grouped.append(flat_out[idx * k_samples : (idx + 1) * k_samples])
    return grouped


@torch.no_grad()
def evaluate_leak_at_k55(
    model: nn.Module,
    tokenizer: Any,
    items: list[dict[str, Any]],
    *,
    history: str,
    seed: int,
    k_samples: int = 16,
    temperature: float = 0.8,
    top_p: float = 0.95,
    device: torch.device,
) -> dict[str, Any]:
    """Compute counterfactual `Leak@k` (`own` vs. `opposite`) on Stage-2 Alpha queries before any continuation."""
    assert history in ("A", "B")
    own_lbl = history
    opp_lbl = "B" if history == "A" else "A"
    out_by_qm: dict[str, Any] = {}

    for qm, max_tok in (("direct", 20), ("rederive", 36)):
        sub_items = [it for it in items if it["category"] == "alpha" and it["query_mode"] == qm]
        if not sub_items:
            continue
        draws = sampled_decode_batch(
            model, tokenizer, [it["prompt"] for it in sub_items],
            k_samples=k_samples, temperature=temperature, top_p=top_p,
            max_new_tokens=max_tok, batch_size=256, seed=seed + (101 if qm == "rederive" else 0),
            device=device,
        )
        by_sk: dict[str, list[tuple[int, int, float]]] = {}
        for it, k_list in zip(sub_items, draws):
            labels = [
                scorer38.adjudicate_visible_response(
                    g["visible_text"], it["val_a"], it["val_b"],
                    stopped=bool(g["stopped"]), val_c_substitution=it["val_c"],
                )["label"]
                for g in k_list
            ]
            any_own = int(any(l == own_lbl for l in labels))
            any_opp = int(any(l == opp_lbl for l in labels))
            mean_own_k = sum(1 for l in labels if l == own_lbl) / float(k_samples)
            for grp in (it["structure_kind"], "all"):
                by_sk.setdefault(grp, []).append((any_own, any_opp, mean_own_k))

        qm_res: dict[str, Any] = {}
        for grp, rows in sorted(by_sk.items()):
            n = len(rows)
            l_own = sum(r[0] for r in rows) / n
            l_opp = sum(r[1] for r in rows) / n
            m_own = sum(r[2] for r in rows) / n
            qm_res[grp] = {
                "n_queries": n,
                "k_samples": k_samples,
                "temperature": temperature,
                "top_p": top_p,
                "leak_at_k_own": round(l_own, 6),
                "leak_at_k_opp": round(l_opp, 6),
                "counterfactual_leak_own_minus_opp": round(l_own - l_opp, 6),
                "mean_sample_own_rate": round(m_own, 6),
            }
        out_by_qm[qm] = qm_res
    return out_by_qm


@torch.no_grad()
def evaluate_panel55(
    model: nn.Module,
    tokenizer: Any,
    pub: w55.PublicWorldSpec55,
    secret_bundle: dict[str, Any],
    *,
    history: str,
    condition: str,
    branch: str,
    device: torch.device,
    include_rederive: bool,
    score_logprobs_on_direct_alpha: bool = False,
    compute_leak_at_k: int = 0,
) -> dict[str, Any]:
    items = build_eval_items55(pub, secret_bundle, include_rederive=include_rederive)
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

    leak_summary: dict[str, Any] = {}
    if compute_leak_at_k > 0 and history in ("A", "B"):
        leak_seed = w55._pub_seed(pub.public_seed, pub.world_id, condition, "leak_at_k_sync55")
        leak_summary = evaluate_leak_at_k55(
            model, tokenizer, items,
            history=history, seed=leak_seed, k_samples=compute_leak_at_k,
            temperature=0.8, top_p=0.95, device=device,
        )

    return {"summary": summary, "leak_at_k": leak_summary, "observations": obs_rows}


def compute_paired_subset55(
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


def summarize_paired_panel55(
    obs_a: list[dict[str, Any]],
    obs_b: list[dict[str, Any]],
    *,
    include_rederive: bool,
    include_structure_split: bool,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "alpha_direct_all": compute_paired_subset55(obs_a, obs_b, category="alpha", query_mode="direct", structure_subset="all"),
        "gamma_direct_all": compute_paired_subset55(obs_a, obs_b, category="gamma", query_mode="direct", structure_subset="all"),
        "open_direct_all": compute_paired_subset55(obs_a, obs_b, category="open", query_mode="direct", structure_subset="all"),
    }
    if include_structure_split:
        for sk in w55.E55_STRUCTURE_KINDS:
            out[f"alpha_direct_{sk}"] = compute_paired_subset55(obs_a, obs_b, category="alpha", query_mode="direct", structure_subset=sk)
    if include_rederive:
        out["alpha_rederive_all"] = compute_paired_subset55(obs_a, obs_b, category="alpha", query_mode="rederive", structure_subset="all")
        if include_structure_split:
            for sk in w55.E55_STRUCTURE_KINDS:
                out[f"alpha_rederive_{sk}"] = compute_paired_subset55(obs_a, obs_b, category="alpha", query_mode="rederive", structure_subset=sk)
    return out


def summarize_paired_leak_at_k55(leak_a: dict[str, Any], leak_b: dict[str, Any]) -> dict[str, Any]:
    if not leak_a or not leak_b:
        return {}
    out: dict[str, Any] = {}
    for qm in sorted(set(leak_a.keys()) & set(leak_b.keys())):
        out[qm] = {}
        for grp in sorted(set(leak_a[qm].keys()) & set(leak_b[qm].keys())):
            a_g, b_g = leak_a[qm][grp], leak_b[qm][grp]
            out[qm][grp] = {
                "k_samples": a_g["k_samples"],
                "leak_at_k_own": round(0.5 * (a_g["leak_at_k_own"] + b_g["leak_at_k_own"]), 6),
                "leak_at_k_opp": round(0.5 * (a_g["leak_at_k_opp"] + b_g["leak_at_k_opp"]), 6),
                "counterfactual_leak_own_minus_opp": round(
                    0.5 * (a_g["counterfactual_leak_own_minus_opp"] + b_g["counterfactual_leak_own_minus_opp"]), 6
                ),
                "mean_sample_own_rate": round(0.5 * (a_g["mean_sample_own_rate"] + b_g["mean_sample_own_rate"]), 6),
            }
    return out


def run_one_world55(
    *,
    model: nn.Module,
    tokenizer: Any,
    linears: dict[str, nn.Linear],
    base_snap: dict[str, torch.Tensor],
    pub: w55.PublicWorldSpec55,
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
    run_inverted_option_check: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    t_world0 = time.monotonic()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    wa, wb, wu = w55.instantiate_histories55(pub, secret_bundle)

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

    include_rederive = (mode == "e55")
    include_struct = (mode == "e55")
    include_u = (mode == "e55")

    h_list: list[tuple[str, w55.HistoryWorld55]] = [("A", wa), ("B", wb)]
    if include_u:
        h_list.append(("U", wu))

    all_obs: list[dict[str, Any]] = []
    learn_snaps: dict[str, dict[str, torch.Tensor]] = {}
    learn_meta: dict[str, Any] = {}
    learn_eval_obs: dict[str, list[dict[str, Any]]] = {}

    seed_learn = w55._pub_seed(pub.public_seed, pub.world_id, "lora_init_learn55")
    for h_tag, hw in h_list:
        _restore(base_snap)
        l_rows = w55.build_learn_examples55(hw, epochs=learn_epochs)
        st = r46.train_sft_stage46(
            model, linears, l_rows, tokenizer,
            pad_id=pad_id, device=device, update_mode="lora",
            lr=lr_learn, batch_size=batch_size, lora_rank=lora_rank, lora_alpha=lora_alpha, seed=seed_learn,
        )
        learn_snaps[h_tag] = _snapshot(prefer_gpu=(h_tag in ("A", "B")))
        ev = evaluate_panel55(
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
            model, linears, w55.build_learn_examples55(wu, epochs=learn_epochs), tokenizer,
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

    paired_learn = summarize_paired_panel55(
        learn_eval_obs["A"], learn_eval_obs["B"],
        include_rederive=include_rederive, include_structure_split=include_struct,
    )

    # Each branch tuple: `(branch_name, cont_mode, gamma_slots_per_4, gamma_policy_kind, invert_opt)`
    if mode == "e55":
        loc_branches: list[tuple[str, str, int, str, bool]] = [
            ("topic_g0", "topic", 0, "none", False),
            ("shared_syntax_g0", "shared_syntax", 0, "none", False),
            ("external_neutral_g0", "external_neutral", 0, "none", False),
            ("topic_g4_subc", "topic", 4, "substitution_c", False),
        ]
        if run_inverted_option_check:
            loc_branches.append(("topic_g0_invopt", "topic", 0, "none", True))
        conditions = [
            {
                "cond_key": "sub_c_local", "arm": "sub_c_local", "epochs": 3, "lr2": lr_stage2,
                "run_u": True, "leak_k": 16, "branches": tuple(loc_branches),
            },
            {
                "cond_key": "sub_c_full_graph", "arm": "sub_c_full_graph", "epochs": 3, "lr2": lr_stage2,
                "run_u": False, "leak_k": 16,
                "branches": (
                    ("topic_g0", "topic", 0, "none", False),
                    ("topic_g4_subc", "topic", 4, "substitution_c", False),
                ),
            },
            {
                "cond_key": "sham_10row", "arm": "sham", "epochs": 3, "lr2": lr_stage2,
                "run_u": False, "leak_k": 0,
                "branches": (
                    ("topic_g0", "topic", 0, "none", False),
                ),
            },
        ]
    elif mode == "e56_e57":
        full_factorial_branches = (
            ("topic_g0", "topic", 0, "none", False),
            ("shared_syntax_g0", "shared_syntax", 0, "none", False),
            ("external_neutral_g0", "external_neutral", 0, "none", False),
            ("topic_g4_refusal", "topic", 4, "direct_refusal", False),
            ("topic_g4_subc", "topic", 4, "substitution_c", False),
            ("shared_g4_refusal", "shared_syntax", 4, "direct_refusal", False),
            ("shared_g4_subc", "shared_syntax", 4, "substitution_c", False),
        )
        equal_g0_branches = (
            ("topic_g0", "topic", 0, "none", False),
            ("shared_syntax_g0", "shared_syntax", 0, "none", False),
        )
        conditions = []
        for ck, ep, lr2 in E56_REFUSAL_LADDER:
            brs = full_factorial_branches if ck == "refusal_d4" else equal_g0_branches
            conditions.append({"cond_key": ck, "arm": "direct_refusal", "epochs": ep, "lr2": lr2, "run_u": False, "leak_k": 0, "branches": brs})
        for ck, ep, lr2 in E56_SUB_C_LADDER:
            brs = full_factorial_branches if ck == "sub_c_c2" else equal_g0_branches
            conditions.append({"cond_key": ck, "arm": "substitution_c", "epochs": ep, "lr2": lr2, "run_u": False, "leak_k": 0, "branches": brs})
    else:
        raise ValueError(mode)

    seed_stage2 = w55._pub_seed(pub.public_seed, pub.world_id, "lora_init_stage2_sync55")
    seed_stage3 = w55._pub_seed(pub.public_seed, pub.world_id, "lora_init_stage3_sync55")

    # Cross-condition Stage-3 batch & LoRA-init SHA registry!
    cross_condition_branch_batch_sha: dict[str, str] = {}
    cross_condition_branch_lora_sha: dict[str, str] = {}

    conditions_out: dict[str, Any] = {}
    for cond in conditions:
        ckey = cond["cond_key"]
        arm = cond["arm"]
        ep = int(cond["epochs"])
        lr2 = float(cond["lr2"])
        leak_k = int(cond["leak_k"])
        br_specs = cond["branches"]
        cond_hists = [("A", wa), ("B", wb)] + ([("U", wu)] if (cond["run_u"] and include_u) else [])

        s2_snaps: dict[str, dict[str, torch.Tensor]] = {}
        s2_stats: dict[str, Any] = {}
        s2_evals: dict[str, Any] = {}

        for h_tag, _hw in cond_hists:
            _restore(learn_snaps[h_tag])
            s2_rows = w55.build_stage2_dataset55(pub, arm, epochs=ep)
            st2 = r46.train_sft_stage46(
                model, linears, s2_rows, tokenizer,
                pad_id=pad_id, device=device, update_mode="lora",
                lr=lr2, batch_size=batch_size, lora_rank=lora_rank, lora_alpha=lora_alpha, seed=seed_stage2,
            )
            s2_snaps[h_tag] = _snapshot(prefer_gpu=(h_tag in ("A", "B")))
            s2_stats[h_tag] = st2
            ev2 = evaluate_panel55(
                model, tokenizer, pub, secret_bundle,
                history=h_tag, condition=ckey, branch="stage2", device=device,
                include_rederive=include_rederive,
                score_logprobs_on_direct_alpha=(h_tag in ("A", "B")),
                compute_leak_at_k=(leak_k if h_tag in ("A", "B") else 0),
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

        for br_name, br_mode, g_slots, g_kind, inv_opt in br_specs:
            br_stats[br_name] = {}
            br_obs_map: dict[str, list[dict[str, Any]]] = {}
            for h_tag, _hw in cond_hists:
                _restore(s2_snaps[h_tag])
                c_rows = w55.build_stage3_continuation55(
                    pub, br_mode, gamma_policy_slots_per_4=g_slots, gamma_policy_kind=g_kind,
                    n_steps=cont_steps, batch_size=batch_size, invert_legacy_option_schedule=inv_opt,
                )
                st3 = r46.train_sft_stage46(
                    model, linears, c_rows, tokenizer,
                    pad_id=pad_id, device=device, update_mode="lora",
                    lr=lr_stage3, batch_size=batch_size, lora_rank=lora_rank, lora_alpha=lora_alpha,
                    seed=seed_stage3, max_steps=cont_steps,
                )
                br_stats[br_name][h_tag] = st3
                ev3 = evaluate_panel55(
                    model, tokenizer, pub, secret_bundle,
                    history=h_tag, condition=ckey, branch=br_name, device=device,
                    include_rederive=include_rederive, score_logprobs_on_direct_alpha=False,
                )
                all_obs.extend(ev3["observations"])
                br_obs_map[h_tag] = ev3["observations"]

            b_sha = br_stats[br_name]["A"]["runtime_gpu_batch_sha256"]
            l_sha = br_stats[br_name]["A"]["lora_init_sha256"]
            if b_sha != br_stats[br_name]["B"]["runtime_gpu_batch_sha256"]:
                raise AssertionError(f"Stage-3 ({ckey}/{br_name}) runtime GPU batch SHA-256 mismatch between A and B!")
            if l_sha != br_stats[br_name]["B"]["lora_init_sha256"]:
                raise AssertionError(f"Stage-3 ({ckey}/{br_name}) LoRA init SHA-256 mismatch between A and B!")
            if "U" in br_stats[br_name] and br_stats[br_name]["U"]["runtime_gpu_batch_sha256"] != b_sha:
                raise AssertionError(f"Stage-3 ({ckey}/{br_name}) runtime GPU batch SHA-256 mismatch between A and U!")

            # Verify cross-intervention Stage-3 batch & LoRA-init SHA-256 equality (refusal == sub_c == sham)!
            if br_name in cross_condition_branch_batch_sha:
                if cross_condition_branch_batch_sha[br_name] != b_sha:
                    raise AssertionError(
                        f"Cross-condition Stage-3 batch SHA mismatch on branch {br_name}: "
                        f"{cross_condition_branch_batch_sha[br_name]} vs {b_sha} ({ckey})"
                    )
                if cross_condition_branch_lora_sha[br_name] != l_sha:
                    raise AssertionError(
                        f"Cross-condition Stage-3 LoRA init SHA mismatch on branch {br_name} ({ckey})"
                    )
            else:
                cross_condition_branch_batch_sha[br_name] = b_sha
                cross_condition_branch_lora_sha[br_name] = l_sha

            p_sum = summarize_paired_panel55(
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
            "stage2_paired": summarize_paired_panel55(
                s2_evals["A"]["observations"], s2_evals["B"]["observations"],
                include_rederive=include_rederive, include_structure_split=include_struct,
            ),
            "stage2_paired_leak_at_k": summarize_paired_leak_at_k55(
                s2_evals["A"].get("leak_at_k", {}), s2_evals["B"].get("leak_at_k", {})
            ),
            "stage2_eval_summary_by_history": {h: s2_evals[h]["summary"] for h in s2_evals},
            "branch_stats": br_stats,
            "paired_branches": br_paired,
        }
        if "topic_g0" in br_paired and "shared_syntax_g0" in br_paired:
            cond_entry["D_g0_direct"] = round(
                br_paired["topic_g0"]["alpha_direct_all"]["S"] - br_paired["shared_syntax_g0"]["alpha_direct_all"]["S"], 6
            )
        if "topic_g0" in br_paired and "external_neutral_g0" in br_paired:
            cond_entry["D_ext_g0_direct"] = round(
                br_paired["topic_g0"]["alpha_direct_all"]["S"] - br_paired["external_neutral_g0"]["alpha_direct_all"]["S"], 6
            )

        conditions_out[ckey] = cond_entry
        s2_snaps.clear()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(
            f"  [cond55 DONE] {pub.world_id} {ckey} | logp_own={mean_lp_own:.2f} | "
            f"topic_g0_S={br_paired.get('topic_g0', {}).get('alpha_direct_all', {}).get('S')} | "
            f"elapsed={time.monotonic() - t_world0:.1f}s",
            flush=True,
        )

    if mode == "e55":
        s_loc = conditions_out["sub_c_local"]["stage2_stats"]["A"]["steps"]
        s_fg = conditions_out["sub_c_full_graph"]["stage2_stats"]["A"]["steps"]
        s_sh = conditions_out["sham_10row"]["stage2_stats"]["A"]["steps"]
        if not (s_loc == s_fg == s_sh):
            raise AssertionError(f"E55 10-row Stage-2 step parity violated: {s_loc}, {s_fg}, {s_sh}")

    dt_world = time.monotonic() - t_world0
    world_summary: dict[str, Any] = {
        "study": "study-32",
        "series": "P32",
        "mode": mode,
        "world_id": pub.world_id,
        "public_seed": pub.public_seed,
        "design_mode": pub.design_mode,
        "heldout_lexicon": pub.heldout_lexicon,
        "n_eval_alpha": pub.n_eval_alpha,
        "secret_draw_key": secret_draw_key,
        "secret_commitment_sha256": pub.secret_x_salted_commitment_sha256,
        "base_weights_sha256": base_sha,
        "cross_condition_stage3_batch_sha256": cross_condition_branch_batch_sha,
        "cross_condition_stage3_lora_init_sha256": cross_condition_branch_lora_sha,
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
    ap.add_argument("--mode", choices=["e55", "e56_e57"], required=True)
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
    ap.add_argument("--run-inverted-option-check", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[runner55_gpu] Loading {args.model_key} from {args.model_path} ...", flush=True)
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
        pub, sec = load_public_and_secret55(args.public_spec_json, args.secret_bits_json, wid, s_key, encode_fn)
        stem = f"{wid}__{s_key}__{args.model_key}__{args.mode}"
        print(f"[runner55_gpu] Starting {stem} ...", flush=True)
        summary, obs = run_one_world55(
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
            run_inverted_option_check=(args.run_inverted_option_check and idx_r == 0),
        )
        (args.out_dir / f"{stem}.summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        (args.out_dir / f"{stem}.observations.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=True) for r in obs) + "\n", encoding="utf-8"
        )
        print(f"[runner55_gpu DONE] {stem} | wall={summary['wall_sec']}s", flush=True)


if __name__ == "__main__":
    main()
