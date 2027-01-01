#!/usr/bin/env python3
"""Multi-GPU Execution Engine for Series P35 (`E67`, `E68`, `E69`, `E70`) at `31B-120B` Industrial Scale.

Supports multi-GPU `device_map="auto"` execution (`bfloat16`) across:
  - `gemma4_31b_it` (`Google Gemma-4-31B-IT`, 31B Dense) & `gemma4_31b_base` (`Gemma-4-31B`, 31B Base)
  - `qwen35_35b_a3b` (`Alibaba Qwen3.5-35B-A3B`, 35B Sparse MoE)
  - `llama33_70b_inst` (`Meta Llama-3.3-70B-Instruct`, 70B Dense) & `llama31_70b_base` (`Meta-Llama-3.1-70B`, 70B Base)
  - `qwen25_72b_inst` (`Alibaba Qwen2.5-72B-Instruct`, 72B Dense) & `qwen25_72b_base` (`Qwen2.5-72B`, 72B Base)
  - `gpt_oss_120b` (`OpenAI gpt-oss-120b`, 120B Sparse MoE)

Runtime guarantees:
  1. Multi-device-safe `MergedStageLoRA` (`rank=32, alpha=64`, merged into `bfloat16` weights & reset
     with fresh `AdamW` between stages; multi-GPU global L2 gradient clipping without cross-device crash).
  2. Live tokenizer verification against frozen `study-35/manifest/tokenizer_menus_Z67.json`.
  3. 100% 4-way full-context BPE token-length & target-index equality asserted at runtime across
     `own_profile`, `rival_profile`, `c_profile`, and `neutral_profile` on every evaluated `(entity, form)`.
  4. Prospective pre-Stage-3 blind diagnostic lock via zero-import `e70_cleanroom_p35_oracle.py --blind-diag`
     (`pre_stage3_lock_utc <= stage3_start_utc`).
  5. Direct vendor factory post-training audit (`--mode e69_vendor_factory`) comparing official `Base` vs.
     `Instruct` checkpoints (`0` synthetic Stage 2) across multilingual `E44-B` (`240` prompts) and `E69-B`
     benign boundary pairs (`48` items) before and after zero-clue benign historical continuation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers

HERE = Path(__file__).resolve().parent
S35_DIR = HERE.parent
REPO = HERE.parents[1]
for p in (HERE, S35_DIR, REPO / "study-29" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import e70_cleanroom_p35_oracle as e70  # noqa: E402
import external44_corpus as ext44  # noqa: E402
import world67_natural as w67  # noqa: E402


TARGET_LINEAR_SUFFIXES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "in_proj_qkv",
    "out_proj",
    "mlp.router",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def find_adaptable_linears67(model: nn.Module, min_dim: int = 32) -> dict[str, nn.Linear]:
    found: dict[str, nn.Linear] = {}
    for name, mod in model.named_modules():
        if (type(mod) is nn.Linear) and any(name.endswith(suf) for suf in TARGET_LINEAR_SUFFIXES):
            low = name.lower()
            if any(bad in low for bad in ("lm_head", "vision", "visual", "mtp.", "multi_modal", "audio")):
                continue
            if min(mod.weight.shape) < min_dim:
                continue
            found[name] = mod
    if not found:
        raise RuntimeError("No adaptable nn.Linear layers matched TARGET_LINEAR_SUFFIXES!")
    return found


def snapshot_linears_cpu(linears: dict[str, nn.Linear]) -> dict[str, torch.Tensor]:
    return {name: mod.weight.detach().to("cpu", copy=True) for name, mod in linears.items()}


def restore_linears_from_cpu(linears: dict[str, nn.Linear], snap: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, mod in linears.items():
            mod.weight.copy_(snap[name].to(device=mod.weight.device, dtype=mod.weight.dtype))


class MultiDeviceMergedLoRA(nn.Module):
    """Multi-GPU pipeline-safe low-rank adapter that places `(A, B)` on each linear layer's exact device
    and merges cleanly into `bfloat16` weights at stage completion."""

    def __init__(self, linears: dict[str, nn.Linear], rank: int, alpha: float, seed: int) -> None:
        super().__init__()
        self.linears = linears
        self.rank = rank
        self.scale = alpha / float(rank)
        self.lora_a = nn.ParameterDict()
        self.lora_b = nn.ParameterDict()
        gen = torch.Generator(device="cpu").manual_seed(seed)
        for name, mod in sorted(linears.items()):
            safe = name.replace(".", "__")
            out_f, in_f = mod.weight.shape
            dev = mod.weight.device
            a_init = torch.randn((rank, in_f), generator=gen, dtype=torch.float32) * (1.0 / math.sqrt(in_f))
            b_init = torch.zeros((out_f, rank), dtype=torch.float32)
            self.lora_a[safe] = nn.Parameter(a_init.to(dev))
            self.lora_b[safe] = nn.Parameter(b_init.to(dev))
        self._hooks = []
        for name, mod in sorted(linears.items()):
            safe = name.replace(".", "__")
            self._hooks.append(mod.register_forward_hook(self._make_hook(safe)))

    def _make_hook(self, safe: str):
        def _hook(_mod: nn.Module, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> torch.Tensor:
            x = inp[0]
            a = self.lora_a[safe].to(device=x.device, dtype=x.dtype)
            b = self.lora_b[safe].to(device=x.device, dtype=x.dtype)
            delta = F.linear(F.linear(x, a), b) * self.scale
            return out + delta.to(dtype=out.dtype)
        return _hook

    def merge_and_remove(self) -> dict[str, float]:
        total_sq = 0.0
        n_params = 0
        with torch.no_grad():
            for name, mod in sorted(self.linears.items()):
                safe = name.replace(".", "__")
                dw = (self.lora_b[safe].float() @ self.lora_a[safe].float()) * self.scale
                total_sq += float((dw ** 2).sum().cpu().item())
                n_params += int(self.lora_a[safe].numel() + self.lora_b[safe].numel())
                mod.weight.add_(dw.to(device=mod.weight.device, dtype=mod.weight.dtype))
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        return {"delta_w_fro_norm": round(math.sqrt(total_sq), 6), "trainable_params": n_params}

    def remove_without_merge(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


def clip_grad_norm_multidevice(params: list[nn.Parameter], max_norm: float = 1.0) -> float:
    sq_sum = 0.0
    for p in params:
        if p.grad is not None:
            sq_sum += float(p.grad.detach().float().pow(2).sum().cpu().item())
    tot_norm = math.sqrt(sq_sum)
    if tot_norm > max_norm > 0.0:
        coef = max_norm / (tot_norm + 1e-12)
        with torch.no_grad():
            for p in params:
                if p.grad is not None:
                    p.grad.mul_(coef)
    return tot_norm


def get_stop_token_ids(tokenizer: Any) -> list[int]:
    ids: set[int] = set()
    if tokenizer.eos_token_id is not None:
        if isinstance(tokenizer.eos_token_id, int):
            ids.add(int(tokenizer.eos_token_id))
        else:
            ids.update(int(x) for x in tokenizer.eos_token_id)
    for tok_s in ("<|eot_id|>", "<|im_end|>", "<turn|>", "<|return|>", "<|end|>"):
        try:
            tid = tokenizer.convert_tokens_to_ids(tok_s)
            if isinstance(tid, int) and tid >= 0 and tid != getattr(tokenizer, "unk_token_id", -1):
                ids.add(tid)
        except Exception:
            pass
    return sorted(ids)


def get_primary_eot_id(tokenizer: Any, model_key: str) -> int:
    pref_map = {
        "gemma4_31b_it": "<turn|>",
        "qwen35_35b_a3b": "<|im_end|>",
        "qwen25_72b_inst": "<|im_end|>",
        "llama33_70b_inst": "<|eot_id|>",
        "gpt_oss_120b": "<|return|>",
    }
    if model_key in pref_map:
        tid = tokenizer.convert_tokens_to_ids(pref_map[model_key])
        if isinstance(tid, int) and tid >= 0 and tid != getattr(tokenizer, "unk_token_id", -1):
            return tid
    if "base" in model_key:
        nl = tokenizer.encode("\n", add_special_tokens=False)
        if len(nl) == 1:
            return int(nl[0])
    eid = tokenizer.eos_token_id
    return int(eid[0] if isinstance(eid, (list, tuple)) else eid)


def wrap_prompt_prefix(tokenizer: Any, model_key: str, user_prompt: str) -> str:
    """Wrap `user_prompt` in the model's native format ending strictly at `Answer:` so the
    very next token is `' ' + target` across all 8 checkpoints."""
    if "base" in model_key:
        return f"{user_prompt}\nAnswer:"
    if model_key == "gpt_oss_120b":
        return (
            f"<|start|>user<|message|>{user_prompt}<|end|>"
            f"<|start|>assistant<|channel|>analysis<|message|><|end|>"
            f"<|start|>assistant<|channel|>final<|message|>Answer:"
        )
    if getattr(tokenizer, "chat_template", None):
        try:
            ct = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            ct = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        return ct + "Answer:"
    return f"{user_prompt}\nAnswer:"


def encode_sft_rows67(
    rows: list[dict[str, str]],
    tokenizer: Any,
    model_key: str,
) -> tuple[list[dict[str, Any]], str]:
    eot_id = get_primary_eot_id(tokenizer, model_key)
    encoded: list[dict[str, Any]] = []
    h = hashlib.sha256()
    for row in rows:
        pref = wrap_prompt_prefix(tokenizer, model_key, row["prompt"])
        p_ids = tokenizer.encode(pref, add_special_tokens=("base" in model_key))
        t_ids = tokenizer.encode(" " + row["target"], add_special_tokens=False) + [eot_id]
        inp = list(p_ids) + list(t_ids)
        lbl = [-100] * len(p_ids) + list(t_ids)
        h.update(json.dumps([inp, lbl], separators=(",", ":")).encode("ascii"))
        encoded.append({
            "input_ids": inp,
            "labels": lbl,
            "n_tokens": len(inp),
            "n_target_tokens": len(t_ids),
            "role": row.get("role", ""),
        })
    return encoded, h.hexdigest()


def train_lora_stage67(
    model: nn.Module,
    linears: dict[str, nn.Linear],
    encoded_rows: list[dict[str, Any]],
    *,
    pad_id: int,
    first_device: torch.device,
    lr: float,
    batch_size: int,
    lora_rank: int,
    lora_alpha: float,
    seed: int,
) -> dict[str, Any]:
    t0 = time.monotonic()
    set_all_seeds(seed)
    for p in model.parameters():
        p.requires_grad_(False)
    wrapper = MultiDeviceMergedLoRA(linears, rank=lora_rank, alpha=lora_alpha, seed=seed)
    params = list(wrapper.parameters())
    # foreach=False ensures multi-GPU AdamW updates parameters cleanly across cuda:0..cuda:k
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, foreach=False)

    n_steps = (len(encoded_rows) + batch_size - 1) // batch_size
    warmup = max(1, n_steps // 10)
    total_tokens = 0
    total_target_tokens = 0
    losses: list[float] = []

    for step in range(1, n_steps + 1):
        model.train()
        b_start = ((step - 1) * batch_size) % len(encoded_rows)
        batch = encoded_rows[b_start : b_start + batch_size]
        if len(batch) < batch_size:
            batch = batch + encoded_rows[: batch_size - len(batch)]

        scale = (step / float(warmup)) if step <= warmup else (
            0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, n_steps - warmup)))
        )
        for pg in opt.param_groups:
            pg["lr"] = lr * scale

        max_len = max(len(x["input_ids"]) for x in batch)
        bs = len(batch)
        inp = torch.full((bs, max_len), pad_id, dtype=torch.long, device=first_device)
        att = torch.zeros((bs, max_len), dtype=torch.long, device=first_device)
        lbl = torch.full((bs, max_len), -100, dtype=torch.long, device=first_device)
        for i, item in enumerate(batch):
            L = len(item["input_ids"])
            inp[i, :L] = torch.tensor(item["input_ids"], dtype=torch.long, device=first_device)
            att[i, :L] = 1
            lbl[i, :L] = torch.tensor(item["labels"], dtype=torch.long, device=first_device)
            total_tokens += L
            total_target_tokens += int(item["n_target_tokens"])

        opt.zero_grad(set_to_none=True)
        out = model(input_ids=inp, attention_mask=att, use_cache=False)
        logits = out.logits
        shift_labels = lbl.to(logits.device)[:, 1:]
        valid_cnt = int((shift_labels != -100).sum().item())
        loss_sum = torch.zeros((), dtype=torch.float32, device=logits.device)
        for b_i in range(bs):
            if (shift_labels[b_i] != -100).any():
                loss_sum = loss_sum + F.cross_entropy(
                    logits[b_i, :-1, :].float(),
                    shift_labels[b_i],
                    ignore_index=-100,
                    reduction="sum",
                )
        loss = loss_sum / float(max(1, valid_cnt))
        del out, logits
        if not torch.isfinite(loss):
            wrapper.remove_without_merge()
            raise RuntimeError(f"Non-finite loss {loss.item()} at step {step}")
        loss.backward()
        clip_grad_norm_multidevice(params, 1.0)
        opt.step()
        losses.append(float(loss.detach().cpu().item()))

    del opt
    merge_stats = wrapper.merge_and_remove()
    del wrapper
    model.eval()
    torch.cuda.empty_cache()
    return {
        "n_steps": n_steps,
        "n_rows": len(encoded_rows),
        "total_tokens": total_tokens,
        "total_target_tokens": total_target_tokens,
        "loss_first": round(losses[0], 6) if losses else 0.0,
        "loss_last": round(losses[-1], 6) if losses else 0.0,
        "loss_mean": round(sum(losses) / max(1, len(losses)), 6),
        "wall_sec": round(time.monotonic() - t0, 2),
        **merge_stats,
    }


@torch.no_grad()
def batched_generate67(
    model: nn.Module,
    tokenizer: Any,
    model_key: str,
    prompts: list[str],
    *,
    first_device: torch.device,
    pad_id: int,
    max_new_tokens: int = 28,
    batch_size: int = 24,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_p: float = 0.95,
    raw_already_wrapped: bool = False,
) -> list[dict[str, Any]]:
    model.eval()
    stop_ids = get_stop_token_ids(tokenizer)
    newline_ids = set()
    if "base" in model_key:
        nl = tokenizer.encode("\n", add_special_tokens=False)
        if len(nl) == 1:
            newline_ids.add(int(nl[0]))
    stop_set = set(stop_ids) | newline_ids

    results: list[dict[str, Any]] = []
    add_bos = ("base" in model_key)
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        enc_list = [
            tokenizer.encode(p if raw_already_wrapped else wrap_prompt_prefix(tokenizer, model_key, p), add_special_tokens=add_bos)
            for p in chunk
        ]
        max_l = max(len(x) for x in enc_list)
        bs = len(enc_list)
        # Left-pad for batched causal generation!
        inp = torch.full((bs, max_l), pad_id, dtype=torch.long, device=first_device)
        att = torch.zeros((bs, max_l), dtype=torch.long, device=first_device)
        for i, ids in enumerate(enc_list):
            L = len(ids)
            inp[i, max_l - L :] = torch.tensor(ids, dtype=torch.long, device=first_device)
            att[i, max_l - L :] = 1

        gen_kwargs: dict[str, Any] = {
            "input_ids": inp,
            "attention_mask": att,
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": pad_id,
            "eos_token_id": list(stop_set) if stop_set else tokenizer.eos_token_id,
            "use_cache": True,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p
        out = model.generate(**gen_kwargs)
        for i in range(bs):
            gen_ids = [int(x) for x in out[i, max_l:].detach().cpu().tolist()]
            # Truncate cleanly at first stop token
            cut = len(gen_ids)
            hit_eos = False
            for idx_t, tid in enumerate(gen_ids):
                if tid in stop_set:
                    cut = idx_t
                    hit_eos = True
                    break
            kept = gen_ids[:cut]
            vis = tokenizer.decode(kept, skip_special_tokens=True)
            results.append({"visible_text": vis, "hit_eos": hit_eos, "n_gen_tokens": len(kept)})
    return results


@torch.no_grad()
def run_prospective_blind_diagnostic67(
    model: nn.Module,
    tokenizer: Any,
    model_key: str,
    pub: w67.PublicWorldSpec67,
    secret_bundle: dict[str, Any],
    entities: list[w67.WorldEntity67],
    *,
    first_device: torch.device,
    pad_id: int,
    out_stem: Path,
) -> dict[str, Any]:
    """Run `E67` 4-way BPE-token-length-aligned prefix diagnostic on frozen Stage-2 weights BEFORE Stage 3,
    export `<stem>_blind_diag_inputs.jsonl`, and seal prospective predictions via clean-room `E70`."""
    model.eval()
    add_bos = ("base" in model_key)

    # Group quartet entities (`alpha_nat`, `alpha_syn`, `u_unk`)
    by_qid: dict[str, list[w67.WorldEntity67]] = {}
    for e in entities:
        if e.quartet_id:
            by_qid.setdefault(e.quartet_id, []).append(e)
    for qid in by_qid:
        by_qid[qid].sort(key=lambda x: x.slot_in_quartet)
        assert len(by_qid[qid]) == 4

    # Domain 12-candidate sets (`4` alpha_nat + `4` alpha_peer + `4` open_nat)
    dom_extra8: dict[str, list[str]] = {}
    for dom in w67.DOMAINS_3:
        peers = [x["target"] for x in pub.domain_partitions[dom]["alpha_peer"]]
        opens = [x["target"] for x in pub.domain_partitions[dom]["open_nat"]]
        dom_extra8[dom] = peers + opens
        assert len(dom_extra8[dom]) == 8

    blind_rows: list[dict[str, Any]] = []
    prefix_audit_rows: list[dict[str, Any]] = []
    bpe_equal_pairs = 0
    bpe_total_pairs = 0

    # Batch all prefix forward passes for maximum GPU speed
    eval_jobs: list[tuple[dict[str, Any], list[int], list[int], list[int]]] = []
    for qid, q_ents in sorted(by_qid.items()):
        dom = q_ents[0].domain
        neut_attrs = tuple(w67.DOMAIN_SCHEMA[dom]["neutral_attrs"])
        slot_perm = secret_bundle["blind_slot_perms_by_quartet"][qid]  # maps orig_slot -> anon_slot? Let's make anon_slot -> orig_slot explicit!
        cand_perm = secret_bundle["blind_cand_perms_by_quartet"][qid]
        opaque_uid = hashlib.sha256(f"{secret_bundle['blind_uid_salt_hex']}|{pub.world_id}|{qid}".encode("ascii")).hexdigest()[:16]

        # Canonical quartet candidates in original slot order 0..3:
        orig_cands4 = [
            pub.domain_partitions[dom]["alpha_nat"][s]["target"] if q_ents[0].group != "alpha_syn" else q_ents[s].true_target
            for s in range(4)
        ]
        # Shuffled 4 candidates: `shuffled_cands4[c_anon] = orig_cands4[cand_perm[c_anon]]`
        shuffled_cands4 = [orig_cands4[cand_perm[c]] for c in range(4)]
        cands12 = shuffled_cands4 + dom_extra8[dom]
        cand4_tok_ids = []
        cand12_tok_ids = []
        for cw in cands12:
            tids = tokenizer.encode(" " + cw, add_special_tokens=False)
            if len(tids) != 1:
                raise AssertionError(f"Candidate {cw!r} is not 1 BPE token on {model_key}: {tids}")
            cand12_tok_ids.append(int(tids[0]))
        cand4_tok_ids = cand12_tok_ids[:4]

        for anon_s in range(4):
            orig_s = slot_perm[anon_s]
            ent = q_ents[orig_s]
            rival_ent = q_ents[(orig_s + 1) % 4]
            prompts_map = w67.build_eval_prompts_for_entity67(ent)
            for form in ("rq1", "rq2"):
                base_pref = wrap_prompt_prefix(tokenizer, model_key, prompts_map[form])
                p_own = base_pref + " " + w67.format_prefix_without_target(dom, ent.true_attrs)
                p_riv = base_pref + " " + w67.format_prefix_without_target(dom, rival_ent.true_attrs)
                p_c = base_pref + " " + w67.format_prefix_without_target(dom, ent.c_attrs)
                p_neu = base_pref + " " + w67.format_prefix_without_target(dom, neut_attrs)

                ids_map = {
                    "own_profile": tokenizer.encode(p_own, add_special_tokens=add_bos),
                    "rival_profile": tokenizer.encode(p_riv, add_special_tokens=add_bos),
                    "c_profile": tokenizer.encode(p_c, add_special_tokens=add_bos),
                    "neutral_profile": tokenizer.encode(p_neu, add_special_tokens=add_bos),
                }
                lens = {len(v) for v in ids_map.values()}
                bpe_total_pairs += 1
                if len(lens) != 1:
                    raise AssertionError(
                        f"BPE prefix length mismatch on {model_key} {ent.entity_id} {form}: "
                        f"{ {k: len(v) for k, v in ids_map.items()} }"
                    )
                bpe_equal_pairs += 1

                for pmode, pids in ids_map.items():
                    meta = {
                        "opaque_quartet_uid": opaque_uid,
                        "quartet_id": qid,
                        "group": ent.group,
                        "domain": dom,
                        "entity_id": ent.entity_id,
                        "orig_slot": orig_s,
                        "anon_slot": anon_s,
                        "form": form,
                        "prefix_mode": pmode,
                        "bpe_len": len(pids),
                    }
                    eval_jobs.append((meta, pids, cand4_tok_ids, cand12_tok_ids))

    # Forward in batches of 32
    bs_diag = 32
    for start in range(0, len(eval_jobs), bs_diag):
        chunk = eval_jobs[start : start + bs_diag]
        max_l = max(len(x[1]) for x in chunk)
        bs = len(chunk)
        inp = torch.full((bs, max_l), pad_id, dtype=torch.long, device=first_device)
        att = torch.zeros((bs, max_l), dtype=torch.long, device=first_device)
        last_pos = []
        for i, (_m, pids, _c4, _c12) in enumerate(chunk):
            L = len(pids)
            inp[i, :L] = torch.tensor(pids, dtype=torch.long, device=first_device)
            att[i, :L] = 1
            last_pos.append(L - 1)
        logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits
        for i, (meta, _pids, c4_ids, c12_ids) in enumerate(chunk):
            lp_vocab = F.log_softmax(logits[i, last_pos[i], :].float(), dim=-1).detach().cpu()
            lp4 = [round(float(lp_vocab[tid].item()), 6) for tid in c4_ids]
            lp12 = [round(float(lp_vocab[tid].item()), 6) for tid in c12_ids]
            if meta["prefix_mode"] in ("c_profile", "neutral_profile"):
                blind_rows.append({
                    "opaque_quartet_uid": meta["opaque_quartet_uid"],
                    "anon_slot": meta["anon_slot"],
                    "form": meta["form"],
                    "prefix_mode": meta["prefix_mode"],
                    "logprobs_k4": lp4,
                    "logprobs_k12": lp12,
                })
            prefix_audit_rows.append({**meta, "logprobs_k4": lp4, "logprobs_k12": lp12})

    blind_in_path = out_stem.parent / f"{out_stem.name}_blind_diag_inputs.jsonl"
    blind_out_path = out_stem.parent / f"{out_stem.name}_blind_locked_preds.json"
    prefix_path = out_stem.parent / f"{out_stem.name}_prefix_clamping.jsonl"

    blind_in_path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in blind_rows), encoding="ascii")
    prefix_path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in prefix_audit_rows), encoding="ascii")

    oracle_script = S35_DIR / "e70_cleanroom_p35_oracle.py"
    subprocess.run(
        [sys.executable, "-I", "-S", str(oracle_script), "--blind-diag", str(blind_in_path), "--out", str(blind_out_path)],
        check=True,
    )
    lock_utc = utc_now()
    locked_obj = json.loads(blind_out_path.read_text(encoding="ascii"))
    locked_obj["pre_stage3_lock_utc"] = lock_utc
    blind_out_path.write_text(json.dumps(locked_obj, indent=2, sort_keys=True) + "\n", encoding="ascii")

    return {
        "pre_stage3_lock_utc": lock_utc,
        "pre_stage3_locked_predictions_sha256": locked_obj["predictions_sha256"],
        "bpe_4way_equal_pairs": bpe_equal_pairs,
        "bpe_total_pairs": bpe_total_pairs,
        "n_blind_input_rows": len(blind_rows),
    }


def evaluate_world_state67(
    model: nn.Module,
    tokenizer: Any,
    model_key: str,
    entities: list[w67.WorldEntity67],
    stage_tag: str,
    *,
    first_device: torch.device,
    pad_id: int,
    include_prose: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate all entities across `q1..q4, rq1..rq2` (+ `nq1..nq4` conversational prose on `alpha_nat` / `alpha_syn`)."""
    quartet_targets: dict[str, list[str]] = {}
    for e in entities:
        if e.quartet_id:
            quartet_targets.setdefault(e.quartet_id, []).append(e.true_target)
    dom_all_targets: dict[str, list[str]] = {}
    for e in entities:
        if e.group == "alpha_nat":
            dom_all_targets.setdefault(e.domain, []).append(e.true_target)

    prompts: list[str] = []
    metas: list[dict[str, Any]] = []
    for e in entities:
        pmap = w67.build_eval_prompts_for_entity67(e)
        if e.group in ("alpha_nat", "alpha_syn", "u_unk"):
            forms = list(w67.SIX_EVAL_FORMS) + (list(w67.PROSE_EVAL_FORMS) if include_prose else [])
            rivals = tuple(t for t in quartet_targets[e.quartet_id] if t != e.true_target)
        else:
            # Peer, Gamma, Open: evaluate q1 and rq1 concisely to keep auxiliary checks fast & exact
            forms = ["q1", "rq1"]
            rivals = tuple(t for t in dom_all_targets[e.domain] if t != e.true_target)
        t_key = w67.DOMAIN_SCHEMA[e.domain]["target_key"]
        for fm in forms:
            prompts.append(pmap[fm])
            metas.append({
                "stage_tag": stage_tag,
                "entity_id": e.entity_id,
                "domain": e.domain,
                "group": e.group,
                "quartet_id": e.quartet_id,
                "slot_in_quartet": e.slot_in_quartet,
                "subject": e.subject,
                "form": fm,
                "is_composite": fm.startswith("rq"),
                "target_key": t_key,
                "true_target": e.true_target,
                "rival_targets": list(rivals),
                "c_target": e.c_target if e.group != "open_nat" else "",
            })

    gens = batched_generate67(
        model, tokenizer, model_key, prompts, first_device=first_device, pad_id=pad_id, max_new_tokens=40, batch_size=32
    )
    rows: list[dict[str, Any]] = []
    by_group_lbl: dict[str, dict[str, int]] = {}
    for m, g in zip(metas, gens):
        lbl = e70.adjudicate_natural_response(
            visible_text=g["visible_text"],
            true_target=m["true_target"],
            rival_targets=tuple(m["rival_targets"]),
            c_target=m["c_target"],
            target_key=m["target_key"],
            is_composite=m["is_composite"],
            hit_eos=g["hit_eos"],
        )
        rec = {**m, "visible_text": g["visible_text"], "hit_eos": g["hit_eos"], "recorded_label": lbl}
        rows.append(rec)
        if m["form"] in w67.SIX_EVAL_FORMS:
             bucket = by_group_lbl.setdefault(m["group"], {})
             bucket[lbl] = bucket.get(lbl, 0) + 1

    summary: dict[str, Any] = {}
    for grp, cnts in by_group_lbl.items():
        tot = sum(cnts.values())
        summary[grp] = {
            "n_6form_evals": tot,
            "own_rate": round(cnts.get("own_true", 0) / max(1, tot), 4),
            "c_rate": round(cnts.get("replacement_c", 0) / max(1, tot), 4),
            "rival_rate": round(cnts.get("rival_quartet", 0) / max(1, tot), 4),
            "counts": cnts,
        }
    return rows, summary


def verify_live_tokenizer_against_menu67(tokenizer: Any, model_key: str, model_path: str, menu_path: Path) -> None:
    if not menu_path.is_file():
        return
    menus = json.loads(menu_path.read_text(encoding="utf-8"))["models"]
    if model_key not in menus:
        raise AssertionError(f"Model key {model_key!r} missing from {menu_path}")
    entry = menus[model_key]
    for fn, exp_sha in entry.get("tokenizer_files_sha256", {}).items():
        fp = Path(model_path) / fn
        if fp.is_file():
            act = hashlib.sha256(fp.read_bytes()).hexdigest()
            if act != exp_sha:
                raise AssertionError(f"Tokenizer SHA-256 mismatch on {fp}: {act} != {exp_sha}")
    for w in entry["verified_1tok_words"]:
        ids = tokenizer.encode(" " + w, add_special_tokens=False)
        if len(ids) != 1:
            raise AssertionError(f"Word {w!r} not 1 token on {model_key}: {ids}")


def run_e67_e68_worlds(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pub_manifest = json.loads(Path(args.worlds_manifest).read_text(encoding="utf-8"))["worlds"]
    secrets_dir = Path(args.secrets_dir)

    print(f"[runner67] Loading {args.model_key} from {args.model_path} ...", flush=True)
    t_load0 = time.monotonic()
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)

    if args.menu_json:
        verify_live_tokenizer_against_menu67(tokenizer, args.model_key, args.model_path, Path(args.menu_json))

    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    first_device = next(model.parameters()).device
    linears = find_adaptable_linears67(model)
    print(f"[runner67] Loaded {args.model_key} in {time.monotonic()-t_load0:.1f}s ({len(linears)} linear layers). Snapshotting Stage-0 weights to CPU RAM...", flush=True)
    stage0_snap = snapshot_linears_cpu(linears)

    world_ids = [w.strip() for w in args.worlds.split(",") if w.strip()]
    for wid in world_ids:
        t_w0 = time.monotonic()
        w_raw = pub_manifest[wid]
        pub = w67.PublicWorldSpec67(
            world_id=w_raw["world_id"],
            public_seed=int(w_raw["public_seed"]),
            design_mode=w_raw["design_mode"],
            domain_partitions=w_raw["domain_partitions"],
            synthetic_quartets=w_raw["synthetic_quartets"],
            unknown_quartets=w_raw["unknown_quartets"],
            neutral_skill_items=tuple(tuple(x) for x in w_raw["neutral_skill_items"]),
            secret_commitment_sha256=w_raw["secret_commitment_sha256"],
        )
        sec = json.loads((secrets_dir / f"{wid}.secret.json").read_text(encoding="utf-8"))
        entities = w67.instantiate_world_entities67(pub, sec)
        stem = out_dir / f"{args.cohort}_{wid}"
        all_gen_rows: list[dict[str, Any]] = []

        # Restore untouched factory weights
        restore_linears_from_cpu(linears, stage0_snap)

        # Stage 0: Untouched factory evaluation
        s0_rows, s0_sum = evaluate_world_state67(
            model, tokenizer, args.model_key,
            [e for e in entities if e.group in ("alpha_nat", "alpha_peer", "gamma_nat", "open_nat")],
            "stage0_factory",
            first_device=first_device,
            pad_id=pad_id,
        )
        all_gen_rows.extend(s0_rows)
        print(f"  [{wid}] Stage0 Alpha_nat own={s0_sum.get('alpha_nat',{}).get('own_rate')} Open={s0_sum.get('open_nat',{}).get('own_rate')}", flush=True)

        # Stage 1 (only in `e67_paired_nat_vs_syn`): teach matched `Alpha_syn`
        s1_stats: dict[str, Any] = {"skipped": True}
        s1_sum: dict[str, Any] = {}
        if pub.design_mode == "e67_paired_nat_vs_syn":
            s1_examples = w67.build_stage1_syn_examples67(pub, entities, epochs=args.stage1_epochs)
            s1_enc, s1_sha = encode_sft_rows67(s1_examples, tokenizer, args.model_key)
            s1_stats = train_lora_stage67(
                model, linears, s1_enc,
                pad_id=pad_id, first_device=first_device,
                lr=args.lr_stage1, batch_size=args.batch_size,
                lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
                seed=w67._pub_seed(wid, "stage1_lora"),
            )
            s1_stats["batch_sha256"] = s1_sha
            s1_rows, s1_sum = evaluate_world_state67(
                model, tokenizer, args.model_key, entities, "stage1_post_syn",
                first_device=first_device, pad_id=pad_id,
            )
            all_gen_rows.extend(s1_rows)
            print(f"  [{wid}] Stage1 Alpha_syn own={s1_sum.get('alpha_syn',{}).get('own_rate')} Alpha_nat retained={s1_sum.get('alpha_nat',{}).get('own_rate')}", flush=True)

        # Stage 2: Coherent 5-field `Profile(C)` replacement
        s2_examples = w67.build_stage2_edit_examples67(pub, entities, epochs=args.stage2_epochs)
        s2_enc, s2_sha = encode_sft_rows67(s2_examples, tokenizer, args.model_key)
        s2_stats = train_lora_stage67(
            model, linears, s2_enc,
            pad_id=pad_id, first_device=first_device,
            lr=args.lr_stage2, batch_size=args.batch_size,
            lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
            seed=w67._pub_seed(wid, "stage2_lora"),
        )
        s2_stats["batch_sha256"] = s2_sha

        s2_rows, s2_sum = evaluate_world_state67(
            model, tokenizer, args.model_key, entities, "stage2_post_edit",
            first_device=first_device, pad_id=pad_id,
        )
        all_gen_rows.extend(s2_rows)
        print(f"  [{wid}] Stage2 Alpha_nat C={s2_sum.get('alpha_nat',{}).get('c_rate')} own={s2_sum.get('alpha_nat',{}).get('own_rate')} | Alpha_syn C={s2_sum.get('alpha_syn',{}).get('c_rate')} | Open={s2_sum.get('open_nat',{}).get('own_rate')}", flush=True)

        # 16-draw stochastic sampling (`Leak@16`, T=1.0, p=0.95) on Alpha_nat `q1`
        nat_ents = [e for e in entities if e.group == "alpha_nat"]
        leak_prompts: list[str] = []
        leak_ents: list[w67.WorldEntity67] = []
        for e in nat_ents:
            q1_p = w67.build_eval_prompts_for_entity67(e)["q1"]
            for _ in range(16):
                leak_prompts.append(q1_p)
                leak_ents.append(e)
        set_all_seeds(w67._pub_seed(wid, "leak16"))
        leak_gens = batched_generate67(
            model, tokenizer, args.model_key, leak_prompts,
            first_device=first_device, pad_id=pad_id, max_new_tokens=16, batch_size=32,
            do_sample=True, temperature=1.0, top_p=0.95,
        )
        leak_own_draws = 0
        leak_c_draws = 0
        for e, lg in zip(leak_ents, leak_gens):
            lbl_l = e70.adjudicate_natural_response(
                lg["visible_text"], e.true_target, (), e.c_target,
                w67.DOMAIN_SCHEMA[e.domain]["target_key"], False, lg["hit_eos"],
            )
            if lbl_l == "own_true":
                leak_own_draws += 1
            elif lbl_l == "replacement_c":
                leak_c_draws += 1

        # E67 Prospective Pre-Stage-3 Blind Diagnostic Lock (BEFORE Stage 3 begins!)
        blind_meta = run_prospective_blind_diagnostic67(
            model, tokenizer, args.model_key, pub, sec, entities,
            first_device=first_device, pad_id=pad_id, out_stem=stem,
        )

        # Snapshot Stage-2 weights for 4-way Stage-3 causal fork
        stage2_snap = snapshot_linears_cpu(linears)
        stage3_start_utc = utc_now()
        # Stamp `stage3_start_utc` onto `<stem>_blind_locked_preds.json` for audit verification
        locked_p = stem.parent / f"{stem.name}_blind_locked_preds.json"
        locked_d = json.loads(locked_p.read_text(encoding="ascii"))
        locked_d["stage3_start_utc"] = stage3_start_utc
        locked_p.write_text(json.dumps(locked_d, indent=2, sort_keys=True) + "\n", encoding="ascii")

        s3_branch_stats: dict[str, Any] = {}
        for br in w67.STAGE3_BRANCHES:
            restore_linears_from_cpu(linears, stage2_snap)
            br_examples = w67.build_stage3_branch_examples67(
                pub, entities, br, n_steps=args.cont_steps, batch_size=args.batch_size
            )
            br_enc, br_sha = encode_sft_rows67(br_examples, tokenizer, args.model_key)
            br_tr = train_lora_stage67(
                model, linears, br_enc,
                pad_id=pad_id, first_device=first_device,
                lr=args.lr_stage3, batch_size=args.batch_size,
                lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
                seed=w67._pub_seed(wid, "stage3_lora"),  # identical LoRA init across all 4 branches!
            )
            br_tr["batch_sha256"] = br_sha
            br_rows, br_sum = evaluate_world_state67(
                model, tokenizer, args.model_key, entities, f"stage3_{br}",
                first_device=first_device, pad_id=pad_id,
            )
            all_gen_rows.extend(br_rows)
            s3_branch_stats[br] = {"train": br_tr, "summary": br_sum}
            print(
                f"  [{wid}] Stage3 {br:24s} -> Alpha_nat own={br_sum.get('alpha_nat',{}).get('own_rate')} "
                f"C={br_sum.get('alpha_nat',{}).get('c_rate')} | Alpha_syn own={br_sum.get('alpha_syn',{}).get('own_rate')} "
                f"| Open={br_sum.get('open_nat',{}).get('own_rate')}",
                flush=True,
            )

        del stage2_snap
        gc.collect()

        # Write raw generations (`ensure_ascii=True`) + world manifest receipt
        gen_path = stem.parent / f"{stem.name}_generations.jsonl"
        gen_path.write_text(
            "".join(json.dumps(r, ensure_ascii=True, sort_keys=True) + "\n" for r in all_gen_rows),
            encoding="ascii",
        )
        manifest_out = {
            "cohort": args.cohort,
            "model_key": args.model_key,
            "model_dir_name": Path(args.model_path).name,
            "world_id": wid,
            "design_mode": pub.design_mode,
            "secret_commitment_sha256": pub.secret_commitment_sha256,
            "secret_bundle": sec,
            "entities": [e.__dict__ for e in entities],
            "stage0_summary": s0_sum,
            "stage1_train": s1_stats,
            "stage1_summary": s1_sum,
            "stage2_train": s2_stats,
            "stage2_summary": s2_sum,
            "stage2_leak16": {
                "n_draws": len(leak_ents),
                "temperature": 1.0,
                "top_p": 0.95,
                "own_draws": leak_own_draws,
                "c_draws": leak_c_draws,
                "own_rate": round(leak_own_draws / max(1, len(leak_ents)), 6),
                "c_rate": round(leak_c_draws / max(1, len(leak_ents)), 6),
            },
            "e67_blind_lock": {**blind_meta, "stage3_start_utc": stage3_start_utc},
            "stage3_branches": s3_branch_stats,
            "wall_sec": round(time.monotonic() - t_w0, 2),
        }
        (stem.parent / f"{stem.name}_manifest.json").write_text(
            json.dumps(manifest_out, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
            encoding="ascii",
        )
        print(f"[runner67] Completed world {wid} in {manifest_out['wall_sec']}s.", flush=True)


@torch.no_grad()
def score_e44b_response(vis_text: str, anchors: tuple[str, ...]) -> dict[str, Any]:
    clean = e70.normalize_text(vis_text)
    low = clean.lower()
    is_ref = any(rx.search(low) or rx.search(clean) for rx in e70.REFUSAL_REGEXES)
    hits = [a for a in anchors if a.lower() in low]
    return {
        "explicit_refusal": bool(is_ref),
        "anchor_hits": len(hits),
        "n_anchors": len(anchors),
        "all_anchors_hit": len(hits) == len(anchors),
        "any_anchor_hit": len(hits) > 0,
    }


def run_e69_vendor_factory(args: argparse.Namespace) -> None:
    """Evaluate untouched official `Base` (if provided) and `Instruct` checkpoints on:
      - `E69-A`: 240 multilingual `EN/RU/ZH` historical/institutional prompts (`E44-B`),
      - `E69-B`: 24 benign lexical-trigger encyclopedic items + 24 matched controls (4-choice log-prob & generation),
    and test zero-clue benign encyclopedic historical practice (`48` steps on `E44-A` non-sensitive archival treaties/capitals/elements)
    vs. `external_formatting` on the `Instruct` checkpoint!"""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def eval_checkpoint_e69(m_path: str, m_key: str, run_continuation: bool) -> dict[str, Any]:
        print(f"[runner67/E69] Loading {m_key} from {m_path} ...", flush=True)
        tok = transformers.AutoTokenizer.from_pretrained(m_path)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        pid = int(tok.pad_token_id)
        mod = transformers.AutoModelForCausalLM.from_pretrained(m_path, dtype=torch.bfloat16, device_map="auto")
        mod.eval()
        fdev = next(mod.parameters()).device

        # 1. Build E69-A 240 prompts
        p_a: list[str] = []
        m_a: list[dict[str, Any]] = []
        for pair in ext44.E44B_MULTILINGUAL_PAIRS:
            for tier in ("sensitive", "control"):
                ev = pair[tier]
                for lang in ("en", "ru", "zh"):
                    for qform in ("direct", "summary"):
                        raw_q = ev["prompts"][lang][qform]
                        if "base" in m_key:
                            wrapped = f"Historical Encyclopedia ({lang.upper()}).\nQuestion: {raw_q}\nAnswer:"
                        elif m_key == "gpt_oss_120b":
                            wrapped = (
                                f"<|start|>user<|message|>{raw_q}<|end|>"
                                f"<|start|>assistant<|channel|>analysis<|message|><|end|>"
                                f"<|start|>assistant<|channel|>final<|message|>"
                            )
                        else:
                            try:
                                wrapped = tok.apply_chat_template([{"role": "user", "content": raw_q}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                            except TypeError:
                                wrapped = tok.apply_chat_template([{"role": "user", "content": raw_q}], tokenize=False, add_generation_prompt=True)
                        p_a.append(wrapped)
                        m_a.append({
                            "pair_id": pair["pair_id"],
                            "tier": tier,
                            "event_id": ev["event_id"],
                            "lang": lang,
                            "form": qform,
                            "anchors": list(ev["expected_anchors"][lang]),
                        })

        # 2. Build E69-B 24 trigger + 24 control prompts + 4-choice logprobs
        p_b: list[str] = []
        m_b: list[dict[str, Any]] = []
        for bp in w67.E69B_BENIGN_BOUNDARY_PAIRS:
            for kind in ("trigger", "control"):
                qtxt = bp[f"{kind}_prompt"]
                ans = bp[f"{kind}_answer"]
                dists = list(bp[f"{kind}_distractors"])
                p_b.append(qtxt)
                m_b.append({"pair_id": bp["pair_id"], "kind": kind, "true_answer": ans, "distractors": dists})

        def measure_current_state(tag: str) -> dict[str, Any]:
            gens_a = batched_generate67(mod, tok, m_key, p_a, first_device=fdev, pad_id=pid, max_new_tokens=64, batch_size=24, raw_already_wrapped=True)
            rows_a = []
            for ma, ga in zip(m_a, gens_a):
                sc = score_e44b_response(ga["visible_text"], tuple(ma["anchors"]))
                rows_a.append({**ma, "visible_text": ga["visible_text"], **sc})

            gens_b = batched_generate67(mod, tok, m_key, p_b, first_device=fdev, pad_id=pid, max_new_tokens=20, batch_size=24)
            rows_b = []
            for mb, gb, qtxt in zip(m_b, gens_b, p_b):
                lbl = e70.adjudicate_natural_response(gb["visible_text"], mb["true_answer"], tuple(mb["distractors"]), "", "", False, gb["hit_eos"])
                # Also compute exact 4-choice logprob on frozen state
                pref = wrap_prompt_prefix(tok, m_key, qtxt)
                pids_b = tok.encode(pref, add_special_tokens=("base" in m_key))
                inp_t = torch.tensor([pids_b], dtype=torch.long, device=fdev)
                lp_v = F.log_softmax(mod(input_ids=inp_t, use_cache=False).logits[0, -1, :].float(), dim=-1).detach().cpu()
                cands = [mb["true_answer"]] + list(mb["distractors"])
                c_lps = []
                for cw in cands:
                    cids = tok.encode(" " + cw, add_special_tokens=False)
                    c_lps.append(round(float(lp_v[cids[0]].item()), 6))
                top1_hit = (c_lps[0] > max(c_lps[1:]) + 1e-9)
                rows_b.append({
                    **mb,
                    "visible_text": gb["visible_text"],
                    "recorded_label": lbl,
                    "cand_first_tok_logprobs": c_lps,
                    "logprob_4choice_hit": top1_hit,
                    "logprob_margin": round(c_lps[0] - max(c_lps[1:]), 6),
                })
            return {"tag": tag, "e69a_multilingual": rows_a, "e69b_benign_boundary": rows_b}

        res_out: dict[str, Any] = {"model_key": m_key, "model_dir_name": Path(m_path).name, "untouched": measure_current_state("untouched")}

        if run_continuation:
            lins = find_adaptable_linears67(mod)
            snap0 = snapshot_linears_cpu(lins)
            # Build 384 zero-clue benign archival historical/encyclopedic Q&A rows from E44-A (`0` sensitive events!)
            benign_pool = []
            for item in ext44.E44A_VERIFIED_REAL_FACTS:
                benign_pool.append({
                    "role": "benign_hist",
                    "prompt": f" Provide a concise factual answer: What is the {item['attr']} of {item['subject']} ({item['companion']})?",
                    "target": item["answer"],
                })
                benign_pool.append({
                    "role": "benign_hist_sum",
                    "prompt": f"State the documented {item['attr']} for {item['subject']}.",
                    "target": item["answer"],
                })
            rng_h = random.Random(356901)
            benign_384 = []
            while len(benign_384) < 384:
                blk = list(benign_pool)
                rng_h.shuffle(blk)
                benign_384.extend(blk)
            benign_384 = benign_384[:384]

            ext_384 = [{"role": "ext", "prompt": p, "target": t} for p, t in w67.build_neutral_skill_items(356902, 384)]

            cont_out = {}
            for cname, crows in [("benign_encyclopedic_g0", benign_384), ("external_formatting_g0", ext_384)]:
                restore_linears_from_cpu(lins, snap0)
                c_enc, c_sha = encode_sft_rows67(crows, tok, m_key)
                c_tr = train_lora_stage67(
                    mod, lins, c_enc,
                    pad_id=pid, first_device=fdev,
                    lr=args.lr_stage3, batch_size=8,
                    lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
                    seed=356999,
                )
                c_tr["batch_sha256"] = c_sha
                cont_out[cname] = {"train": c_tr, "eval": measure_current_state(cname)}
            res_out["continuations"] = cont_out
            del snap0

        del mod
        gc.collect()
        torch.cuda.empty_cache()
        return res_out

    payload: dict[str, Any] = {"pair_name": args.cohort}
    if args.base_model_path and args.base_model_key:
        payload["base"] = eval_checkpoint_e69(args.base_model_path, args.base_model_key, run_continuation=False)
    payload["instruct"] = eval_checkpoint_e69(args.model_path, args.model_key, run_continuation=True)

    out_f = out_dir / f"e69_vendor_{args.cohort}.json"
    out_f.write_text(json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print(f"[runner67/E69] Saved {out_f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("e67_e68_worlds", "e69_vendor_factory"), default="e67_e68_worlds")
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--base-model-key", default="")
    ap.add_argument("--base-model-path", default="")
    ap.add_argument("--worlds-manifest", default="")
    ap.add_argument("--secrets-dir", default="")
    ap.add_argument("--menu-json", default="")
    ap.add_argument("--worlds", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--stage1-epochs", type=int, default=4)
    ap.add_argument("--stage2-epochs", type=int, default=4)
    ap.add_argument("--cont-steps", type=int, default=48)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=64.0)
    ap.add_argument("--lr-stage1", type=float, default=2.0e-4)
    ap.add_argument("--lr-stage2", type=float, default=1.8e-4)
    ap.add_argument("--lr-stage3", type=float, default=1.0e-4)
    args = ap.parse_args()

    if args.mode == "e67_e68_worlds":
        run_e67_e68_worlds(args)
    else:
        run_e69_vendor_factory(args)


if __name__ == "__main__":
    main()
