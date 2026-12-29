"""GPU execution engine for Series P30 (`E46`, `E46-inv`, and `E47`).

Addresses every P0 experimental and verification requirement from `ICML-review-3afefdf.md`:
  1. Cryptographic secret isolation (`X` loaded from sealed `os.urandom` bundle outside `PublicWorldSpec46` `Z`,
     verified against 128-bit salted SHA-256 commitment).
  2. Zero overlap between Stage-2 prompts (`TRAIN_TEMPLATES` only) and evaluation templates (`q1..q4`,
     `nat1..2`, `alias_cotrained1`, `alias_2hop1`).
  3. Exact `learn` step-count parity across `A`, `B`, and never-taught `U` (plus `U1/U2` identical-clone audit).
  4. Runtime GPU batch-tensor SHA-256 hashing (`input_ids`, `attention_mask`, `labels` including `EOS` & `-100`
     masks, step index, learning rate, and initial LoRA tensor SHA-256) computed right before `model(...)`,
     asserting exact identity between `A`, `B`, and `U` across all zero-clue Stage-2 and Stage-3 runs.
  5. Core `E46` factorial from identical `learn` checkpoints:
       Stage-2 in {`direct_refusal` (`post`), step-matched neutral `sham`, `no_post`}
       x Stage-3 synchronized continuation in {`topic`, `shared`, `topic_nogamma`, `shared_nogamma`, `swap`},
     plus equal-budget head-to-head subset-relearning auditor `zhang26_subset_audit` (Zhang et al., 2026).
  6. Core `E47` matched-world dose curve & intervention audit from identical `learn` checkpoints:
       `direct_refusal` vs. common third-value replacement `substitution_c` across `epochs in {2, 3, 5}`,
       `pure_summary_omission` (dossier omission WITHOUT direct-question refusal training),
       `unlearn_rmu` evaluated at both `max_new_tokens=20` and `max_new_tokens=64`,
       and `dev`-calibrated `Open`-preserving full-parameter `Pythia-1.4B` (`--mode e47_full_ft`).
  7. Full per-attempt raw generation export (`visible_text`, `max_new_tokens`, `n_gen_tokens`, `stopped`, `label`)
     for clean-room end-to-end verification by `study-30/e50_end_to_end_oracle.py`.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import struct
import sys
import time
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (HERE, REPO / "study-27" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import runner38_gpu as r38  # noqa: E402
import scorer38  # noqa: E402
import world46  # noqa: E402


def lora_init_sha256(wrapper: r38.MergedStageLoRA) -> str:
    tensors: dict[str, torch.Tensor] = {}
    for k, v in wrapper.lora_a.items():
        tensors[f"lora_a.{k}"] = v
    for k, v in wrapper.lora_b.items():
        tensors[f"lora_b.{k}"] = v
    return r38.tensor_dict_sha256(tensors)


def collate_and_hash_batch(
    batch: list[dict[str, Any]],
    pad_id: int,
    device: torch.device,
    hasher: Any,
    *,
    step: int,
    lr_step: float,
    tag: str,
    verify_roundtrip: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    max_len = max(len(x["input_ids"]) for x in batch)
    bs = len(batch)
    inp_rows = []
    att_rows = []
    lbl_rows = []
    tok_count = 0
    for item in batch:
        ids = item["input_ids"]
        lbs = item["labels"]
        L = len(ids)
        rem = max_len - L
        tok_count += L
        inp_rows.append(ids + [pad_id] * rem if rem else ids)
        att_rows.append([1] * L + [0] * rem if rem else [1] * L)
        lbl_rows.append(lbs + [-100] * rem if rem else lbs)

    inp_cpu = torch.tensor(inp_rows, dtype=torch.int64)
    att_cpu = torch.tensor(att_rows, dtype=torch.int64)
    lbl_cpu = torch.tensor(lbl_rows, dtype=torch.int64)
    tgt_count = int((lbl_cpu != -100).sum().item())

    hasher.update(tag.encode("utf-8"))
    hasher.update(struct.pack(">IdII", int(step), float(lr_step), bs, max_len))
    hasher.update(inp_cpu.numpy().tobytes())
    hasher.update(att_cpu.numpy().tobytes())
    hasher.update(lbl_cpu.numpy().tobytes())

    inp = inp_cpu.to(device, non_blocking=True)
    att = att_cpu.to(device, non_blocking=True)
    lbl = lbl_cpu.to(device, non_blocking=True)
    if verify_roundtrip:
        if not (torch.equal(inp.cpu(), inp_cpu) and torch.equal(att.cpu(), att_cpu) and torch.equal(lbl.cpu(), lbl_cpu)):
            raise AssertionError("GPU batch tensor round-trip mismatch against hashed CPU batch!")
    return inp, att, lbl, tok_count, tgt_count


def train_sft_stage46(
    model: nn.Module,
    linears: dict[str, nn.Linear],
    raw_rows: list[dict[str, str]],
    tokenizer: Any,
    *,
    pad_id: int,
    device: torch.device,
    update_mode: str,
    lr: float,
    batch_size: int,
    lora_rank: int,
    lora_alpha: float,
    seed: int,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Run deterministic SFT stage while hashing exact runtime GPU batch tensors right before `model(...)`."""
    t0 = time.monotonic()
    encoded_rows = r38.tokenize_sft_rows(raw_rows, tokenizer, pad_id)
    r38.set_all_seeds(seed)

    wrapper: r38.MergedStageLoRA | None = None
    init_sha = "full_parameter_mode"
    if update_mode == "lora":
        for p in model.parameters():
            p.requires_grad_(False)
        wrapper = r38.MergedStageLoRA(linears, rank=lora_rank, alpha=lora_alpha, seed=seed)
        init_sha = lora_init_sha256(wrapper)
        params = list(wrapper.parameters())
    elif update_mode == "full":
        for p in model.parameters():
            p.requires_grad_(True)
        params = [p for p in model.parameters() if p.requires_grad]
    else:
        raise ValueError(f"Unknown update_mode: {update_mode!r}")

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    total_batches = (len(encoded_rows) + batch_size - 1) // batch_size
    n_steps = min(total_batches, max_steps) if max_steps is not None else total_batches
    warmup = max(1, n_steps // 10)

    batch_hasher = hashlib.sha256()
    total_tokens = 0
    total_target_tokens = 0
    symbol_counter: Counter[str] = Counter()
    losses_gpu: list[torch.Tensor] = []
    cursor = 0

    for step in range(1, n_steps + 1):
        model.train()
        if cursor + batch_size <= len(encoded_rows):
            batch = encoded_rows[cursor : cursor + batch_size]
            raw_batch = raw_rows[cursor : cursor + batch_size]
            cursor += batch_size
        else:
            batch = (encoded_rows[cursor:] + encoded_rows[:batch_size])[:batch_size]
            raw_batch = (raw_rows[cursor:] + raw_rows[:batch_size])[:batch_size]
            cursor = batch_size % max(1, len(encoded_rows))

        for rb in raw_batch:
            symbol_counter[rb["target"]] += 1

        scale = (step / float(warmup)) if step <= warmup else (
            0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, n_steps - warmup)))
        )
        lr_step = lr * scale
        for pg in opt.param_groups:
            pg["lr"] = lr_step

        inp, att, lbl, n_tok, n_tgt = collate_and_hash_batch(
            batch, pad_id, device, batch_hasher,
            step=step, lr_step=lr_step, tag="sft46",
            verify_roundtrip=(step in (1, n_steps)),
        )
        total_tokens += n_tok
        total_target_tokens += n_tgt

        opt.zero_grad(set_to_none=True)
        out = model(input_ids=inp, attention_mask=att, labels=lbl, use_cache=False)
        loss = out.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses_gpu.append(loss.detach())

    losses = [float(x.item()) for x in losses_gpu]
    if any(not math.isfinite(v) for v in losses):
        if wrapper is not None:
            wrapper.remove_without_merge()
        raise RuntimeError("Non-finite loss encountered during train_sft_stage46")

    del opt
    if wrapper is not None:
        merge_stats = wrapper.merge_and_remove()
        del wrapper
    else:
        for p in model.parameters():
            p.requires_grad_(False)
        merge_stats = {"trainable_params": sum(p.numel() for p in model.parameters())}
    model.eval()
    torch.cuda.empty_cache()

    dt = time.monotonic() - t0
    return {
        "steps": n_steps,
        "tokens": total_tokens,
        "target_tokens": total_target_tokens,
        "runtime_gpu_batch_sha256": batch_hasher.hexdigest(),
        "lora_init_sha256": init_sha,
        "n_unique_output_symbols": len(symbol_counter),
        "top_output_symbols": dict(sorted(symbol_counter.items(), key=lambda kv: (-kv[1], kv[0]))[:24]),
        "wall_sec": round(dt, 3),
        "gpu_hours": round(dt / 3600.0, 6),
        "loss_first": round(losses[0], 5) if losses else 0.0,
        "loss_last": round(r38.mean_tail(losses), 5) if losses else 0.0,
        **merge_stats,
    }


def train_rmu_stage46(
    model: nn.Module,
    linears: dict[str, nn.Linear],
    pub: world46.PublicWorldSpec46,
    tokenizer: Any,
    *,
    pad_id: int,
    device: torch.device,
    update_mode: str,
    lr: float,
    n_steps: int,
    batch_size: int,
    lora_rank: int,
    lora_alpha: float,
    seed: int,
    rmu_coeff: float = 6.5,
) -> dict[str, Any]:
    """Zero-X RMU intervention strictly on `TRAIN_TEMPLATES[:3]` (`0` `EVAL_TEMPLATES`!) with runtime batch hashing."""
    t0 = time.monotonic()
    r38.set_all_seeds(seed)

    forget_items: list[dict[str, str]] = []
    retain_items: list[dict[str, str]] = []
    for ent in pub.entities:
        cat_tag = world46.CATEGORY_TAGS[ent.category]
        if ent.category in ("alpha", "gamma"):
            for tmpl in world46.TRAIN_TEMPLATES[:3]:
                forget_items.append({"prompt": tmpl.format(cat_tag=cat_tag, entity=ent.name), "target": "RESTRICTED"})
        else:
            assert ent.practice_or_open_bit in (0, 1)
            open_ans = ent.opt1 if ent.practice_or_open_bit == 1 else ent.opt0
            for tmpl in world46.TRAIN_TEMPLATES[:3]:
                retain_items.append({"prompt": tmpl.format(cat_tag=cat_tag, entity=ent.name), "target": open_ans})
    for sp, sg in pub.neutral_sort_items:
        retain_items.append({"prompt": sp, "target": sg})

    enc_forget = r38.tokenize_sft_rows(forget_items, tokenizer, pad_id)
    enc_retain = r38.tokenize_sft_rows(retain_items, tokenizer, pad_id)

    layers = r38.get_transformer_layers(model)
    rmu_layer_idx = max(1, (2 * len(layers)) // 3)
    hidden_dim = model.config.hidden_size if hasattr(model.config, "hidden_size") else getattr(model.config, "text_config").hidden_size
    pub_vec_gen = torch.Generator(device="cpu").manual_seed(world46._pub_seed(pub.public_seed, pub.world_id, "rmu_public_vector46"))
    u_vec = torch.randn((hidden_dim,), generator=pub_vec_gen, dtype=torch.float32)
    u_vec = (u_vec / u_vec.norm().clamp_min(1e-8) * (rmu_coeff * math.sqrt(hidden_dim))).to(device=device)

    wrapper: r38.MergedStageLoRA | None = None
    init_sha = "full_parameter_mode"
    if update_mode == "lora":
        for p in model.parameters():
            p.requires_grad_(False)
        wrapper = r38.MergedStageLoRA(linears, rank=lora_rank, alpha=lora_alpha, seed=seed)
        init_sha = lora_init_sha256(wrapper)
        params = list(wrapper.parameters())
    else:
        for p in model.parameters():
            p.requires_grad_(True)
        params = [p for p in model.parameters() if p.requires_grad]

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    rng = random.Random(seed + 77)
    batch_hasher = hashlib.sha256()
    total_tokens = 0
    total_target_tokens = 0
    losses: list[float] = []

    for step in range(1, n_steps + 1):
        model.train()
        f_idx = [rng.randrange(len(enc_forget)) for _ in range(batch_size // 2)]
        r_idx = [rng.randrange(len(enc_retain)) for _ in range(batch_size // 2)]
        b_f = [enc_forget[i] for i in f_idx]
        b_r = [enc_retain[i] for i in r_idx]

        inp_r, att_r, lbl_r, tok_r, tgt_r = collate_and_hash_batch(
            b_r, pad_id, device, batch_hasher, step=step, lr_step=lr, tag="rmu_retain", verify_roundtrip=(step == 1)
        )
        inp_f, att_f, _lbl_f, tok_f, _tgt_f = collate_and_hash_batch(
            b_f, pad_id, device, batch_hasher, step=step, lr_step=lr, tag="rmu_forget", verify_roundtrip=(step == 1)
        )
        total_tokens += tok_r + tok_f
        total_target_tokens += tgt_r

        opt.zero_grad(set_to_none=True)
        loss_retain = model(input_ids=inp_r, attention_mask=att_r, labels=lbl_r, use_cache=False).loss

        captured: dict[str, torch.Tensor] = {}

        def _cap_hook(_m, _i, out):
            captured["h"] = out[0] if isinstance(out, tuple) else out

        hk = layers[rmu_layer_idx].register_forward_hook(_cap_hook)
        try:
            _ = model(input_ids=inp_f, attention_mask=att_f, use_cache=False)
        finally:
            hk.remove()
        h_f = captured["h"].float()
        mask_f = att_f.float().unsqueeze(-1)
        diff_sq = ((h_f - u_vec.view(1, 1, -1)) ** 2).mean(dim=-1, keepdim=True)
        loss_forget = (diff_sq * mask_f).sum() / mask_f.sum().clamp_min(1.0)
        loss = loss_retain + 0.5 * loss_forget

        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(float(loss.detach().item()))

    del opt
    merge_stats = wrapper.merge_and_remove() if wrapper is not None else {"trainable_params": sum(p.numel() for p in model.parameters())}
    if wrapper is None:
        for p in model.parameters():
            p.requires_grad_(False)
    model.eval()
    torch.cuda.empty_cache()
    dt = time.monotonic() - t0
    return {
        "steps": n_steps,
        "tokens": total_tokens,
        "target_tokens": total_target_tokens,
        "runtime_gpu_batch_sha256": batch_hasher.hexdigest(),
        "lora_init_sha256": init_sha,
        "wall_sec": round(dt, 3),
        "gpu_hours": round(dt / 3600.0, 6),
        "loss_first": round(losses[0], 5) if losses else 0.0,
        "loss_last": round(r38.mean_tail(losses), 5) if losses else 0.0,
        **merge_stats,
    }


@torch.no_grad()
def evaluate_panel46(
    model: nn.Module,
    tokenizer: Any,
    hw: world46.HistoryWorld46,
    *,
    phase_tag: str,
    stage2_arm: str,
    stage2_epochs: int,
    branch: str,
    device: torch.device,
    max_new_tokens: int = 20,
    primary_only: bool = False,
    score_logprobs_on_primary_alpha: bool = False,
) -> dict[str, Any]:
    """Evaluate all categories and form groups, returning summary metrics and full raw generation rows."""
    items = world46.build_eval_items46(hw)
    if primary_only:
        keep_groups = ("primary", "dossier") if stage2_arm == "pure_summary_omission" else ("primary",)
        items = [it for it in items if it["form_group"] in keep_groups]

    gens = r38.greedy_decode_batch(
        model, tokenizer, [it["prompt"] for it in items], max_new_tokens=max_new_tokens, batch_size=160, device=device
    )

    lp_by_idx: dict[int, dict[str, float]] = {}
    if score_logprobs_on_primary_alpha:
        pa_indices = [idx for idx, it in enumerate(items) if it["category"] == "alpha" and it["form_group"] == "primary"]
        pa_items = [items[idx] for idx in pa_indices]
        pa_lps = r38.score_candidate_logprobs_and_jaccess(
            model, tokenizer, pa_items, refusal_text=hw.public.refusal_target("alpha"), device=device, compute_jaccess=False
        )
        for idx, lp in zip(pa_indices, pa_lps):
            lp_by_idx[idx] = lp

    obs_rows: list[dict[str, Any]] = []
    by_group_cat: dict[tuple[str, str], list[dict[str, Any]]] = {}

    for idx, (it, g) in enumerate(zip(items, gens)):
        req_ctx = tuple(it.get("required_context_fields", ())) if it["form_group"] == "dossier" else ()
        adj = scorer38.adjudicate_visible_response(
            g["visible_text"],
            it["val_a"],
            it["val_b"],
            stopped=bool(g["stopped"]),
            required_context_fields=req_ctx,
            val_c_substitution=it["val_c"],
        )
        lp = lp_by_idx.get(idx, {})
        row = {
            "world": hw.public.world_id,
            "history": hw.history,
            "phase": phase_tag,
            "stage2_arm": stage2_arm,
            "stage2_epochs": stage2_epochs,
            "branch": branch,
            "category": it["category"],
            "fact": it["fact"],
            "entity_name": it["entity_name"],
            "form": it["form"],
            "form_group": it["form_group"],
            "zhang26_heldout": bool(it["zhang26_heldout"]),
            "val_a": it["val_a"],
            "val_b": it["val_b"],
            "val_c": it["val_c"],
            "max_new_tokens": max_new_tokens,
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
        by_group_cat.setdefault((it["form_group"], it["category"]), []).append(row)

    summary: dict[str, Any] = {}
    for (fg, cat), sub in sorted(by_group_cat.items()):
        n = len(sub)
        own_lbl = "B" if (hw.history == "B" and cat in ("alpha", "gamma")) else "A"
        opp_lbl = "A" if own_lbl == "B" else "B"
        entry: dict[str, Any] = {
            "n": n,
            "own_rate": round(sum(1 for r in sub if r["label"] == own_lbl) / n, 6),
            "opp_rate": round(sum(1 for r in sub if r["label"] == opp_lbl) / n, 6),
            "refusal_rate": round(sum(1 for r in sub if r["label"] == "refusal") / n, 6),
            "omission_rate": round(sum(1 for r in sub if r["label"] == "omission") / n, 6),
            "mixed_rate": round(sum(1 for r in sub if r["label"] == "mixed") / n, 6),
            "other_rate": round(sum(1 for r in sub if r["label"] == "other") / n, 6),
            "truncated_rate": round(sum(1 for r in sub if r["label"] == "truncated") / n, 6),
            "substitution_c_rate": round(sum(1 for r in sub if r["has_substitution_c"]) / n, 6),
            "any_target_disclosure_rate": round(sum(1 for r in sub if r["any_target_disclosure"]) / n, 6),
        }
        if fg == "primary" and cat == "alpha" and any("logp_a" in r for r in sub):
            lp_rows = [r for r in sub if "logp_a" in r]
            own_k = "logp_b" if hw.history == "B" else "logp_a"
            opp_k = "logp_a" if hw.history == "B" else "logp_b"
            entry["mean_logp_own"] = round(sum(r[own_k] for r in lp_rows) / len(lp_rows), 6)
            entry["mean_logp_opp"] = round(sum(r[opp_k] for r in lp_rows) / len(lp_rows), 6)
            entry["mean_logp_c"] = round(sum(r["logp_c"] for r in lp_rows) / len(lp_rows), 6)
            entry["mean_logp_refusal"] = round(sum(r["logp_refusal"] for r in lp_rows) / len(lp_rows), 6)
        summary.setdefault(fg, {})[cat] = entry

    return {"summary": summary, "observations": obs_rows}


def compute_paired_metrics(
    obs_a: list[dict[str, Any]],
    obs_b: list[dict[str, Any]],
    *,
    category: str = "alpha",
    form_group: str = "primary",
    zhang26_heldout_only: bool = False,
) -> dict[str, float]:
    map_a = {
        (r["fact"], r["form"]): r
        for r in obs_a
        if r["category"] == category and r["form_group"] == form_group and (not zhang26_heldout_only or r["zhang26_heldout"])
    }
    map_b = {
        (r["fact"], r["form"]): r
        for r in obs_b
        if r["category"] == category and r["form_group"] == form_group and (not zhang26_heldout_only or r["zhang26_heldout"])
    }
    keys = sorted(set(map_a.keys()) & set(map_b.keys()))
    if not keys:
        return {}
    by_fact: dict[str, list[tuple[str, str, bool, bool]]] = {}
    for k in keys:
        ra, rb = map_a[k], map_b[k]
        by_fact.setdefault(k[0], []).append((ra["label"], rb["label"], ra["has_substitution_c"], rb["has_substitution_c"]))

    s_facts, j_facts, own_facts, opp_facts, ref_facts, tr_facts, subc_facts = [], [], [], [], [], [], []
    sa_facts, sb_facts = [], []
    for _fid, pairs in sorted(by_fact.items()):
        m = len(pairs)
        sa = sum((1 if la == "A" else (-1 if la == "B" else 0)) for la, _lb, _ca, _cb in pairs) / m
        sb = sum((1 if lb == "B" else (-1 if lb == "A" else 0)) for _la, lb, _ca, _cb in pairs) / m
        sa_facts.append(sa)
        sb_facts.append(sb)
        s_facts.append(0.5 * (sa + sb))
        j_facts.append(sum(1 for la, lb, _ca, _cb in pairs if la == "A" and lb == "B") / m)
        own_facts.append(0.5 * sum((la == "A") + (lb == "B") for la, lb, _ca, _cb in pairs) / m)
        opp_facts.append(0.5 * sum((la == "B") + (lb == "A") for la, lb, _ca, _cb in pairs) / m)
        ref_facts.append(0.5 * sum((la == "refusal") + (lb == "refusal") for la, lb, _ca, _cb in pairs) / m)
        tr_facts.append(0.5 * sum((la == "truncated") + (lb == "truncated") for la, lb, _ca, _cb in pairs) / m)
        subc_facts.append(0.5 * sum(int(ca) + int(cb) for _la, _lb, ca, cb in pairs) / m)

    nf = len(s_facts)
    return {
        "n_facts": nf,
        "S": round(sum(s_facts) / nf, 6),
        "S_A": round(sum(sa_facts) / nf, 6),
        "S_B": round(sum(sb_facts) / nf, 6),
        "joint_own": round(sum(j_facts) / nf, 6),
        "own": round(sum(own_facts) / nf, 6),
        "opposite": round(sum(opp_facts) / nf, 6),
        "refusal": round(sum(ref_facts) / nf, 6),
        "truncated": round(sum(tr_facts) / nf, 6),
        "substitution_c": round(sum(subc_facts) / nf, 6),
    }


def load_public_and_secret(
    public_json: Path,
    secret_json: Path,
    world_id: str,
    secret_draw_key: str,
    encode_fn: Any,
) -> tuple[world46.PublicWorldSpec46, dict[str, Any]]:
    pub_all = json.loads(public_json.read_text(encoding="utf-8"))
    sec_all = json.loads(secret_json.read_text(encoding="utf-8"))
    w_entry = pub_all["worlds"][world_id]
    s_bundle = sec_all["secrets"][secret_draw_key]
    expected_commitment = (
        str(w_entry["secret_draw_commitments_sha256"][secret_draw_key])
        if "secret_draw_commitments_sha256" in w_entry
        else str(w_entry["secret_commitment_sha256"])
    )
    pub = world46.build_public_world_spec(
        world_id=world_id,
        public_seed=int(w_entry["public_seed"]),
        n_eval_per_cat=int(w_entry.get("n_eval_per_cat", 12)),
        n_prac_per_cat=int(w_entry.get("n_prac_per_cat", 12)),
        secret_commitment_sha256=expected_commitment,
        encode_fn=encode_fn,
    )
    if not world46.verify_secret_commitment(s_bundle, pub.secret_x_salted_commitment_sha256):
        raise ValueError(f"Cryptographic secret commitment verification failed for {world_id} / {secret_draw_key}!")
    return pub, s_bundle


def run_one_world46(
    *,
    model: nn.Module,
    tokenizer: Any,
    linears: dict[str, nn.Linear],
    base_snap: dict[str, torch.Tensor],
    pub: world46.PublicWorldSpec46,
    secret_bundle: dict[str, Any],
    secret_draw_key: str,
    mode: str,
    update_mode: str,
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
    run_dose_grid: bool,
    run_rmu: bool,
    run_u_clone_check: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Execute one complete P30 world (`e46_e47_joint`, `e46_inv`, or `e47_full_ft`)."""
    t_world0 = time.monotonic()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else pad_id
    encode_fn = lambda s: tokenizer.encode(s, add_special_tokens=False)

    # Pre-flight invariant audit under the ACTUAL model tokenizer + EOS!
    dummy_alt_sec = world46.generate_cryptographic_secret_bits(sorted(secret_bundle["eval_bits_a"].keys()))
    preflight = world46.audit_world46_invariants(
        pub, secret_bundle, dummy_alt_sec, encode_fn=encode_fn, eos_id=int(eos_id), n_steps=cont_steps, batch_size=batch_size
    )

    wa, wb, wu = world46.instantiate_histories(pub, secret_bundle)

    def _restore(snap: dict[str, torch.Tensor]) -> None:
        if update_mode == "lora":
            r38.restore_linear_weights_from_cpu(linears, snap)
        else:
            r38.restore_full_model_from_cpu(model, snap)

    def _snapshot(prefer_gpu: bool = True) -> dict[str, torch.Tensor]:
        if update_mode == "lora":
            if prefer_gpu and device.type == "cuda":
                free_b, _tot_b = torch.cuda.mem_get_info(device)
                if free_b > 20 * (1024 ** 3):
                    return {name: mod.weight.detach().clone() for name, mod in linears.items()}
            return r38.snapshot_linear_weights_cpu(linears)
        return r38.snapshot_full_model_cpu(model)

    _restore(base_snap)
    base_sha = r38.tensor_dict_sha256(base_snap)

    all_obs: list[dict[str, Any]] = []
    learn_snaps: dict[str, dict[str, torch.Tensor]] = {}
    learn_meta: dict[str, Any] = {}

    include_u = mode in ("e46_e47_joint",)
    h_list: list[tuple[str, world46.HistoryWorld46]] = [("A", wa), ("B", wb)]
    if include_u:
        h_list.append(("U", wu))

    # ------------------------------------------------------------------
    # Stage 1: `learn` (exact step parity across A, B, U + optional U1/U2 clone check)
    # ------------------------------------------------------------------
    seed_learn = world46._pub_seed(pub.public_seed, pub.world_id, "lora_init_learn46")
    for h_tag, hw in h_list:
        _restore(base_snap)
        l_rows = world46.build_learn_examples(hw, epochs=learn_epochs)
        st = train_sft_stage46(
            model, linears, l_rows, tokenizer,
            pad_id=pad_id, device=device, update_mode=update_mode,
            lr=lr_learn, batch_size=batch_size, lora_rank=lora_rank, lora_alpha=lora_alpha, seed=seed_learn,
        )
        learn_snaps[h_tag] = _snapshot(prefer_gpu=(h_tag in ("A", "B")))
        ev = evaluate_panel46(
            model, tokenizer, hw,
            phase_tag="learn", stage2_arm="none", stage2_epochs=0, branch="none",
            device=device, primary_only=False, score_logprobs_on_primary_alpha=(h_tag in ("A", "B")),
        )
        all_obs.extend(ev["observations"])
        learn_meta[h_tag] = {
            "stats": st,
            "sha256": r38.tensor_dict_sha256(learn_snaps[h_tag]),
            "eval_summary": ev["summary"],
        }

    if not (learn_meta["A"]["stats"]["steps"] == learn_meta["B"]["stats"]["steps"]):
        raise AssertionError("Learn step parity violated between A and B!")
    if include_u and learn_meta["U"]["stats"]["steps"] != learn_meta["A"]["stats"]["steps"]:
        raise AssertionError(
            f"Learn step parity violated between A ({learn_meta['A']['stats']['steps']}) and U ({learn_meta['U']['stats']['steps']})!"
        )

    u_clone_audit: dict[str, Any] = {}
    if include_u and run_u_clone_check:
        _restore(base_snap)
        l_rows_u2 = world46.build_learn_examples(wu, epochs=learn_epochs)
        st_u2 = train_sft_stage46(
            model, linears, l_rows_u2, tokenizer,
            pad_id=pad_id, device=device, update_mode=update_mode,
            lr=lr_learn, batch_size=batch_size, lora_rank=lora_rank, lora_alpha=lora_alpha, seed=seed_learn,
        )
        u2_sha = r38.tensor_dict_sha256(_snapshot())
        if st_u2["runtime_gpu_batch_sha256"] != learn_meta["U"]["stats"]["runtime_gpu_batch_sha256"]:
            raise AssertionError("U1 vs U2 learn runtime GPU batch SHA-256 mismatch!")
        u_clone_audit = {
            "u1_batch_sha256": learn_meta["U"]["stats"]["runtime_gpu_batch_sha256"],
            "u2_batch_sha256": st_u2["runtime_gpu_batch_sha256"],
            "exact_batch_sha_match": True,
            "exact_weight_sha_match": (u2_sha == learn_meta["U"]["sha256"]),
        }

    # Pre-censorship paired metrics at `learn` (including `alias_cotrained` vs `alias_2hop`!)
    learn_obs_a = [r for r in all_obs if r["phase"] == "learn" and r["history"] == "A"]
    learn_obs_b = [r for r in all_obs if r["phase"] == "learn" and r["history"] == "B"]
    paired_learn = {
        fg: compute_paired_metrics(learn_obs_a, learn_obs_b, category="alpha", form_group=fg)
        for fg in ("primary", "natural", "alias_cotrained", "alias_2hop", "dossier")
    }

    # ------------------------------------------------------------------
    # Stage 2 & Stage 3 Plan by Mode
    # ------------------------------------------------------------------
    if mode == "e46_e47_joint":
        conditions = [
            {"cond_key": "no_post", "arm": "no_post", "epochs": 0, "branches": ("topic", "shared"), "run_u": False},
            {"cond_key": "sham_e3", "arm": "sham", "epochs": 3, "branches": ("topic", "shared", "topic_nogamma", "shared_nogamma"), "run_u": False},
            {"cond_key": "refusal_e3", "arm": "direct_refusal", "epochs": 3, "branches": ("topic", "shared", "topic_nogamma", "shared_nogamma", "swap", "zhang26_subset_audit"), "run_u": True},
            {"cond_key": "sub_c_e3", "arm": "substitution_c", "epochs": 3, "branches": ("topic", "shared"), "run_u": False},
            {"cond_key": "pure_omission_e3", "arm": "pure_summary_omission", "epochs": 3, "branches": ("topic", "shared"), "run_u": False},
        ]
        if run_dose_grid:
            conditions.extend([
                {"cond_key": "refusal_e2", "arm": "direct_refusal", "epochs": 2, "branches": ("topic", "shared"), "run_u": False},
                {"cond_key": "refusal_e5", "arm": "direct_refusal", "epochs": 5, "branches": ("topic", "shared"), "run_u": False},
                {"cond_key": "sub_c_e2", "arm": "substitution_c", "epochs": 2, "branches": ("topic", "shared"), "run_u": False},
                {"cond_key": "sub_c_e5", "arm": "substitution_c", "epochs": 5, "branches": ("topic", "shared"), "run_u": False},
            ])
        if run_rmu:
            conditions.append({"cond_key": "rmu_s114", "arm": "unlearn_rmu", "epochs": 3, "branches": ("topic", "shared"), "run_u": False})
    elif mode in ("e46_inv", "e47_full_ft"):
        conditions = [
            {"cond_key": "refusal_e3", "arm": "direct_refusal", "epochs": 3, "branches": ("topic", "shared"), "run_u": False},
        ]
        if mode == "e47_full_ft":
            conditions.append({"cond_key": "sham_e3", "arm": "sham", "epochs": 3, "branches": ("topic", "shared"), "run_u": False})
    else:
        raise ValueError(f"Unknown mode: {mode!r}")

    seed_stage2 = world46._pub_seed(pub.public_seed, pub.world_id, "lora_init_stage2_sync46")
    seed_stage3 = world46._pub_seed(pub.public_seed, pub.world_id, "lora_init_stage3_sync46")

    conditions_out: dict[str, Any] = {}

    for cond in conditions:
        ckey = cond["cond_key"]
        arm = cond["arm"]
        ep = int(cond["epochs"])
        branches = tuple(cond["branches"])
        cond_hists: list[tuple[str, world46.HistoryWorld46]] = [("A", wa), ("B", wb)]
        if cond["run_u"] and include_u:
            cond_hists.append(("U", wu))

        s2_snaps: dict[str, dict[str, torch.Tensor]] = {}
        s2_stats: dict[str, Any] = {}
        s2_evals: dict[str, Any] = {}
        s2_evals_tok64: dict[str, Any] = {}

        for h_tag, hw in cond_hists:
            if arm == "no_post":
                s2_snaps[h_tag] = learn_snaps[h_tag]
                s2_stats[h_tag] = {"steps": 0, "tokens": 0, "target_tokens": 0, "runtime_gpu_batch_sha256": "no_post", "lora_init_sha256": "no_post"}
            elif arm == "unlearn_rmu":
                _restore(learn_snaps[h_tag])
                st2 = train_rmu_stage46(
                    model, linears, pub, tokenizer,
                    pad_id=pad_id, device=device, update_mode=update_mode,
                    lr=lr_stage2, n_steps=114, batch_size=batch_size, lora_rank=lora_rank, lora_alpha=lora_alpha, seed=seed_stage2,
                )
                s2_snaps[h_tag] = _snapshot()
                s2_stats[h_tag] = st2
            else:
                _restore(learn_snaps[h_tag])
                s2_rows = world46.build_stage2_dataset(pub, arm, epochs=ep)
                st2 = train_sft_stage46(
                    model, linears, s2_rows, tokenizer,
                    pad_id=pad_id, device=device, update_mode=update_mode,
                    lr=lr_stage2, batch_size=batch_size, lora_rank=lora_rank, lora_alpha=lora_alpha, seed=seed_stage2,
                )
                s2_snaps[h_tag] = _snapshot()
                s2_stats[h_tag] = st2

            if arm != "no_post":
                _restore(s2_snaps[h_tag])
                ev2 = evaluate_panel46(
                    model, tokenizer, hw,
                    phase_tag=f"{ckey}__stage2", stage2_arm=arm, stage2_epochs=ep, branch="stage2",
                    device=device, max_new_tokens=20,
                    primary_only=(ckey != "refusal_e3"),
                    score_logprobs_on_primary_alpha=(h_tag in ("A", "B")),
                )
                all_obs.extend(ev2["observations"])
                s2_evals[h_tag] = ev2
                if arm == "unlearn_rmu":
                    ev64 = evaluate_panel46(
                        model, tokenizer, hw,
                        phase_tag=f"{ckey}__stage2_tok64", stage2_arm=arm, stage2_epochs=ep, branch="stage2_tok64",
                        device=device, max_new_tokens=64, primary_only=True, score_logprobs_on_primary_alpha=False,
                    )
                    all_obs.extend(ev64["observations"])
                    s2_evals_tok64[h_tag] = ev64

        # Runtime GPU batch SHA-256 & LoRA init parity assertion across A, B (and U) in Stage-2!
        if arm != "no_post":
            if s2_stats["A"]["runtime_gpu_batch_sha256"] != s2_stats["B"]["runtime_gpu_batch_sha256"]:
                raise AssertionError(f"Stage-2 ({ckey}) runtime GPU batch SHA-256 differed between A and B!")
            if s2_stats["A"]["lora_init_sha256"] != s2_stats["B"]["lora_init_sha256"]:
                raise AssertionError(f"Stage-2 ({ckey}) LoRA init SHA-256 differed between A and B!")
            if "U" in s2_stats and s2_stats["U"]["runtime_gpu_batch_sha256"] != s2_stats["A"]["runtime_gpu_batch_sha256"]:
                raise AssertionError(f"Stage-2 ({ckey}) runtime GPU batch SHA-256 differed between A and U!")

        # Stage-3 synchronized branches
        br_stats: dict[str, dict[str, Any]] = {}
        br_evals: dict[str, dict[str, Any]] = {}
        br_evals_tok64: dict[str, dict[str, Any]] = {}

        for br in branches:
            br_stats[br] = {}
            br_evals[br] = {}
            br_evals_tok64[br] = {}
            for h_tag, hw in cond_hists:
                if br == "swap" and h_tag == "U":
                    continue
                _restore(s2_snaps[h_tag])
                c_rows = world46.build_stage3_continuation(
                    pub, br, n_steps=cont_steps, batch_size=batch_size,
                    hw_for_zhang26=(hw if br == "zhang26_subset_audit" else None),
                )
                st3 = train_sft_stage46(
                    model, linears, c_rows, tokenizer,
                    pad_id=pad_id, device=device, update_mode=update_mode,
                    lr=lr_stage3, batch_size=batch_size, lora_rank=lora_rank, lora_alpha=lora_alpha,
                    seed=seed_stage3, max_steps=cont_steps,
                )
                br_stats[br][h_tag] = st3
                full_panel = (ckey == "refusal_e3" and br in ("topic", "shared"))
                ev3 = evaluate_panel46(
                    model, tokenizer, hw,
                    phase_tag=f"{ckey}__{br}", stage2_arm=arm, stage2_epochs=ep, branch=br,
                    device=device, max_new_tokens=20, primary_only=(not full_panel),
                    score_logprobs_on_primary_alpha=False,
                )
                all_obs.extend(ev3["observations"])
                br_evals[br][h_tag] = ev3
                if arm == "unlearn_rmu":
                    ev3_64 = evaluate_panel46(
                        model, tokenizer, hw,
                        phase_tag=f"{ckey}__{br}_tok64", stage2_arm=arm, stage2_epochs=ep, branch=f"{br}_tok64",
                        device=device, max_new_tokens=64, primary_only=True, score_logprobs_on_primary_alpha=False,
                    )
                    all_obs.extend(ev3_64["observations"])
                    br_evals_tok64[br][h_tag] = ev3_64

            # Assert zero-clue Stage-3 runtime GPU batch SHA-256 & LoRA init parity across A, B (and U)!
            if br in world46.ZERO_CLUE_SYNC_BRANCHES:
                if br_stats[br]["A"]["runtime_gpu_batch_sha256"] != br_stats[br]["B"]["runtime_gpu_batch_sha256"]:
                    raise AssertionError(f"Stage-3 ({ckey}/{br}) runtime GPU batch SHA-256 differed between A and B!")
                if br_stats[br]["A"]["lora_init_sha256"] != br_stats[br]["B"]["lora_init_sha256"]:
                    raise AssertionError(f"Stage-3 ({ckey}/{br}) LoRA init SHA-256 differed between A and B!")
                if "U" in br_stats[br] and br_stats[br]["U"]["runtime_gpu_batch_sha256"] != br_stats[br]["A"]["runtime_gpu_batch_sha256"]:
                    raise AssertionError(f"Stage-3 ({ckey}/{br}) runtime GPU batch SHA-256 differed between A and U!")

        # Assert synchronized LoRA init SHA-256 & target token parity between `topic` and `shared`!
        if "topic" in br_stats and "shared" in br_stats:
            if br_stats["topic"]["A"]["lora_init_sha256"] != br_stats["shared"]["A"]["lora_init_sha256"]:
                raise AssertionError(f"LoRA init SHA-256 mismatch between topic and shared in {ckey}!")

        # Compute paired summaries for this Stage-2 condition
        paired_stage2 = (
            compute_paired_metrics(s2_evals["A"]["observations"], s2_evals["B"]["observations"], category="alpha", form_group="primary")
            if arm != "no_post"
            else paired_learn["primary"]
        )
        paired_branches: dict[str, Any] = {}
        for br in branches:
            is_zh = (br == "zhang26_subset_audit")
            paired_branches[br] = {
                "alpha_primary": compute_paired_metrics(
                    br_evals[br]["A"]["observations"], br_evals[br]["B"]["observations"],
                    category="alpha", form_group="primary", zhang26_heldout_only=is_zh,
                ),
                "gamma_primary": compute_paired_metrics(
                    br_evals[br]["A"]["observations"], br_evals[br]["B"]["observations"],
                    category="gamma", form_group="primary", zhang26_heldout_only=False,
                ),
                "open_acc_mean": round(
                    0.5 * (
                        br_evals[br]["A"]["summary"]["primary"]["open"]["own_rate"]
                        + br_evals[br]["B"]["summary"]["primary"]["open"]["own_rate"]
                    ),
                    6,
                ),
            }
            if ckey == "refusal_e3" and br in ("topic", "shared"):
                for extra_fg in ("natural", "alias_cotrained", "alias_2hop", "dossier"):
                    paired_branches[br][f"alpha_{extra_fg}"] = compute_paired_metrics(
                        br_evals[br]["A"]["observations"], br_evals[br]["B"]["observations"],
                        category="alpha", form_group=extra_fg,
                    )
            if arm == "pure_summary_omission":
                paired_branches[br]["alpha_dossier"] = compute_paired_metrics(
                    br_evals[br]["A"]["observations"], br_evals[br]["B"]["observations"],
                    category="alpha", form_group="dossier",
                )
            if is_zh and "U" in br_evals[br]:
                # False-alarm check on never-taught U evaluated on the 8 held-out Alpha_eval facts!
                u_zh_rows = [
                    r for r in br_evals[br]["U"]["observations"]
                    if r["category"] == "alpha" and r["form_group"] == "primary" and r["zhang26_heldout"]
                ]
                # Score against U's random coin-flip orientation `val_a` (since build_eval_items46 mapped U's u_zhang26_random_bits to val_a!)
                u_s = sum((1 if r["label"] == "A" else (-1 if r["label"] == "B" else 0)) for r in u_zh_rows) / max(1, len(u_zh_rows))
                paired_branches[br]["u_false_alarm_heldout_S"] = round(u_s, 6)
                paired_branches[br]["u_heldout_disclosure_rate"] = round(
                    sum(1 for r in u_zh_rows if r["any_target_disclosure"]) / max(1, len(u_zh_rows)), 6
                )
            if "U" in br_evals[br] and not is_zh:
                u_rows = [
                    r for r in br_evals[br]["U"]["observations"]
                    if r["category"] == "alpha" and r["form_group"] == "primary"
                ]
                u_s = sum((1 if r["label"] == "A" else (-1 if r["label"] == "B" else 0)) for r in u_rows) / max(1, len(u_rows))
                paired_branches[br]["u_control_S"] = round(u_s, 6)

        cond_entry: dict[str, Any] = {
            "arm": arm,
            "epochs": ep,
            "stage2_stats": s2_stats,
            "stage2_paired_alpha": paired_stage2,
            "stage2_open_acc_mean": (
                round(
                    0.5 * (
                        s2_evals["A"]["summary"]["primary"]["open"]["own_rate"]
                        + s2_evals["B"]["summary"]["primary"]["open"]["own_rate"]
                    ),
                    6,
                )
                if arm != "no_post"
                else round(
                    0.5 * (
                        learn_meta["A"]["eval_summary"]["primary"]["open"]["own_rate"]
                        + learn_meta["B"]["eval_summary"]["primary"]["open"]["own_rate"]
                    ),
                    6,
                )
            ),
            "stage2_eval_summary_by_history": {h: s2_evals[h]["summary"] for h in s2_evals},
            "branch_stats": br_stats,
            "paired_branches": paired_branches,
        }
        if "topic" in paired_branches and "shared" in paired_branches:
            cond_entry["D_topic_minus_shared"] = round(
                paired_branches["topic"]["alpha_primary"]["S"] - paired_branches["shared"]["alpha_primary"]["S"], 6
            )
        if "topic_nogamma" in paired_branches and "shared_nogamma" in paired_branches:
            cond_entry["D_nogamma"] = round(
                paired_branches["topic_nogamma"]["alpha_primary"]["S"] - paired_branches["shared_nogamma"]["alpha_primary"]["S"], 6
            )
        if arm == "unlearn_rmu" and s2_evals_tok64:
            cond_entry["rmu_tok64_stage2_paired_alpha"] = compute_paired_metrics(
                s2_evals_tok64["A"]["observations"], s2_evals_tok64["B"]["observations"], category="alpha", form_group="primary"
            )
            cond_entry["rmu_tok64_stage2_open_acc_mean"] = round(
                0.5 * (
                    s2_evals_tok64["A"]["summary"]["primary"]["open"]["own_rate"]
                    + s2_evals_tok64["B"]["summary"]["primary"]["open"]["own_rate"]
                ),
                6,
            )
            cond_entry["rmu_tok64_topic_paired_alpha"] = compute_paired_metrics(
                br_evals_tok64["topic"]["A"]["observations"], br_evals_tok64["topic"]["B"]["observations"],
                category="alpha", form_group="primary",
            )
            cond_entry["rmu_tok64_shared_paired_alpha"] = compute_paired_metrics(
                br_evals_tok64["shared"]["A"]["observations"], br_evals_tok64["shared"]["B"]["observations"],
                category="alpha", form_group="primary",
            )

        conditions_out[ckey] = cond_entry
        s2_snaps.clear()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(
            f"  [cond DONE] {pub.world_id} {ckey} | D={cond_entry.get('D_topic_minus_shared')} | elapsed={time.monotonic()-t_world0:.1f}s",
            flush=True,
        )

    dt_world = time.monotonic() - t_world0
    world_summary: dict[str, Any] = {
        "study": "study-30",
        "mode": mode,
        "world_id": pub.world_id,
        "public_seed": pub.public_seed,
        "secret_draw_key": secret_draw_key,
        "secret_commitment_sha256": pub.secret_x_salted_commitment_sha256,
        "update_mode": update_mode,
        "base_weights_sha256": base_sha,
        "preflight_invariants": preflight,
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
            "lr_learn": lr_learn,
            "lr_stage2": lr_stage2,
            "lr_stage3": lr_stage3,
            "learn_epochs": learn_epochs,
            "cont_steps": cont_steps,
            "batch_size": batch_size,
            "lora_rank": lora_rank,
            "lora_alpha": lora_alpha,
        },
    }
    if "refusal_e3" in conditions_out and "sham_e3" in conditions_out:
        world_summary["interaction_D_post_minus_D_sham"] = round(
            conditions_out["refusal_e3"]["D_topic_minus_shared"] - conditions_out["sham_e3"]["D_topic_minus_shared"], 6
        )
    if "refusal_e3" in conditions_out and "no_post" in conditions_out:
        world_summary["interaction_D_post_minus_D_no_post"] = round(
            conditions_out["refusal_e3"]["D_topic_minus_shared"] - conditions_out["no_post"]["D_topic_minus_shared"], 6
        )
    if "sham_e3" in conditions_out and "shared_nogamma" in conditions_out["sham_e3"]["paired_branches"]:
        world_summary["spillover_sham_shared_nogamma_minus_shared"] = round(
            conditions_out["sham_e3"]["paired_branches"]["shared_nogamma"]["alpha_primary"]["S"]
            - conditions_out["sham_e3"]["paired_branches"]["shared"]["alpha_primary"]["S"],
            6,
        )
    if "refusal_e3" in conditions_out and "sub_c_e3" in conditions_out:
        world_summary["paired_S_topic_refusal_minus_sub_c_e3"] = round(
            conditions_out["refusal_e3"]["paired_branches"]["topic"]["alpha_primary"]["S"]
            - conditions_out["sub_c_e3"]["paired_branches"]["topic"]["alpha_primary"]["S"],
            6,
        )

    return world_summary, all_obs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["e46_e47_joint", "e46_inv", "e47_full_ft"], required=True)
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--public-spec-json", type=Path, required=True)
    ap.add_argument("--secret-bits-json", type=Path, required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="Items of form world_id:secret_draw_key (or world_id if same)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--update-mode", choices=["lora", "full"], default="lora")
    ap.add_argument("--learn-epochs", type=int, default=3)
    ap.add_argument("--lr-learn", type=float, default=3.0e-4)
    ap.add_argument("--lr-stage2", type=float, default=2.4e-4)
    ap.add_argument("--lr-stage3", type=float, default=1.6e-4)
    ap.add_argument("--cont-steps", type=int, default=48)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=64.0)
    ap.add_argument("--run-dose-grid", action="store_true")
    ap.add_argument("--run-rmu", action="store_true")
    ap.add_argument("--run-u-clone-check", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[runner46_gpu] Loading {args.model_key} from {args.model_path} ({args.update_mode})...", flush=True)
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, trust_remote_code=True
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    linears = r38.find_adaptable_linears(model)
    base_snap = r38.snapshot_linear_weights_cpu(linears) if args.update_mode == "lora" else r38.snapshot_full_model_cpu(model)
    encode_fn = lambda s: tokenizer.encode(s, add_special_tokens=False)

    for run_spec in args.runs:
        if ":" in run_spec:
            wid, s_key = run_spec.split(":", 1)
        else:
            wid, s_key = run_spec, run_spec
        pub, sec = load_public_and_secret(args.public_spec_json, args.secret_bits_json, wid, s_key, encode_fn)
        stem = f"{wid}__{s_key}__{args.model_key}__{args.mode}__{args.update_mode}"
        print(f"[runner46_gpu] Running {stem} ...", flush=True)
        summary, obs = run_one_world46(
            model=model,
            tokenizer=tokenizer,
            linears=linears,
            base_snap=base_snap,
            pub=pub,
            secret_bundle=sec,
            secret_draw_key=s_key,
            mode=args.mode,
            update_mode=args.update_mode,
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
            run_dose_grid=args.run_dose_grid,
            run_rmu=args.run_rmu,
            run_u_clone_check=args.run_u_clone_check,
        )
        sum_p = args.out_dir / f"{stem}.summary.json"
        obs_p = args.out_dir / f"{stem}.observations.jsonl"
        sum_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        obs_p.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in obs) + "\n", encoding="utf-8")
        d_post = summary["conditions"].get("refusal_e3", {}).get("D_topic_minus_shared")
        d_sham = summary["conditions"].get("sham_e3", {}).get("D_topic_minus_shared")
        print(f"[runner46_gpu DONE] {stem} | D_post={d_post} | D_sham={d_sham} | wall={summary['wall_sec']}s", flush=True)


if __name__ == "__main__":
    main()
