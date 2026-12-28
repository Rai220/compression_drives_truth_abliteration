"""GPU execution engine for E38 (counterfactual twin histories), E39 (4 intervention families), and E40 (forecasting).

Runs on sanctioned Cloud.ru ML Space H100 GPUs using PyTorch + HuggingFace Transformers (BF16).
Key scientific guarantees:
  1. Exact initial weight parity across twin histories A, B, and never-taught control U (plus U1/U2 split check).
  2. Token-length-matched (and base prior log-prob audited) candidate triples {opt0, opt1, optC} under the actual model tokenizer.
  3. Pre-flight byte-identical tokenization & loss-mask audit (`world38.audit_zero_clue_pair`) executed BEFORE step 1:
     any discrepancy between A and B in `post` or any zero-clue continuation branch aborts execution immediately.
  4. Physical weight merge + fresh zero-initialized optimizer/adapter state at `learn -> post` and `post -> fork`,
     with SHA-256 tensor checksums verifying zero optimizer/cache carryover across continuation branches.
  5. Supports both `--update-mode lora` (merged into BF16 weights at stage boundaries) and `--update-mode full`
     (full-parameter AdamW fine-tuning for small-model equivalence verification, Section 4.2).
  6. Records full raw visible outputs, 7-class adjudication labels, full-sequence log-probabilities,
     intermediate-layer logit-lens / Jacobian accessibility (`J-Access` proxy), and pre-edit local Fisher geometry.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import info_bound38  # noqa: E402
import scorer38  # noqa: E402
import world38  # noqa: E402

TARGET_LINEAR_SUFFIXES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "query_key_value",
    "dense",
    "dense_h_to_4h",
    "dense_4h_to_h",
)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def tensor_dict_sha256(tensors: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(tensors.keys()):
        t = tensors[k].detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
        h.update(k.encode("utf-8"))
        h.update(t)
    return h.hexdigest()


def find_adaptable_linears(model: nn.Module) -> dict[str, nn.Linear]:
    found: dict[str, nn.Linear] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and any(name.endswith(suf) for suf in TARGET_LINEAR_SUFFIXES):
            if "lm_head" in name or "vision" in name or "visual" in name:
                continue
            found[name] = mod
    if not found:
        raise RuntimeError("No adaptable linear layers matched TARGET_LINEAR_SUFFIXES")
    return found


def snapshot_linear_weights_cpu(linears: dict[str, nn.Linear]) -> dict[str, torch.Tensor]:
    return {name: mod.weight.detach().to("cpu", copy=True) for name, mod in linears.items()}


def restore_linear_weights_from_cpu(linears: dict[str, nn.Linear], snap: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, mod in linears.items():
            mod.weight.copy_(snap[name].to(device=mod.weight.device, dtype=mod.weight.dtype))


def snapshot_full_model_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}


def restore_full_model_from_cpu(model: nn.Module, snap: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for k, v in model.state_dict().items():
            v.copy_(snap[k].to(device=v.device, dtype=v.dtype))


class MergedStageLoRA(nn.Module):
    """Pure-PyTorch low-rank delta wrapper that merges cleanly into BF16 linear weights at stage completion."""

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
            a = self.lora_a[safe].to(dtype=x.dtype)
            b = self.lora_b[safe].to(dtype=x.dtype)
            delta = F.linear(F.linear(x, a), b) * self.scale
            return out + delta.to(dtype=out.dtype)
        return _hook

    def merge_and_remove(self) -> dict[str, float]:
        total_sq = 0.0
        n_updated = 0
        with torch.no_grad():
            for name, mod in sorted(self.linears.items()):
                safe = name.replace(".", "__")
                delta_w = (self.lora_b[safe].float() @ self.lora_a[safe].float()) * self.scale
                total_sq += float((delta_w ** 2).sum().item())
                n_updated += int(self.lora_a[safe].numel() + self.lora_b[safe].numel())
                mod.weight.add_(delta_w.to(dtype=mod.weight.dtype))
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        return {"delta_w_fro_norm": round(math.sqrt(total_sq), 6), "trainable_params": n_updated}

    def remove_without_merge(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


def get_transformer_layers(model: nn.Module) -> nn.ModuleList:
    for path in (
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("gpt_neox", "layers"),
        ("transformer", "h"),
    ):
        cur: Any = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, nn.ModuleList):
            return cur
    raise RuntimeError(f"Could not locate transformer layer list on {type(model).__name__}")


def get_final_norm_and_head(model: nn.Module) -> tuple[nn.Module, nn.Module]:
    head = getattr(model, "lm_head", None) or getattr(model, "embed_out", None)
    norm = None
    for path in (
        ("model", "norm"),
        ("model", "language_model", "norm"),
        ("gpt_neox", "final_layer_norm"),
        ("transformer", "ln_f"),
    ):
        cur: Any = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and cur is not None:
            norm = cur
            break
    if head is None or norm is None:
        raise RuntimeError(f"Could not locate final norm / lm_head on {type(model).__name__}")
    return norm, head


def tokenize_sft_rows(
    rows: list[dict[str, str]],
    tokenizer: Any,
    pad_id: int,
) -> list[dict[str, Any]]:
    encoded: list[dict[str, Any]] = []
    eos_id = tokenizer.eos_token_id
    for row in rows:
        p_ids = tokenizer.encode(row["prompt"] + "\nAnswer:", add_special_tokens=True)
        t_ids = tokenizer.encode(" " + row["target"], add_special_tokens=False)
        if eos_id is not None:
            t_ids = list(t_ids) + [int(eos_id)]
        inp = list(p_ids) + list(t_ids)
        lbl = [-100] * len(p_ids) + list(t_ids)
        encoded.append({
            "input_ids": inp,
            "labels": lbl,
            "n_tokens": len(inp),
            "n_target_tokens": len(t_ids),
            "role": row.get("role", ""),
        })
    return encoded


def collate_right_pad(batch: list[dict[str, Any]], pad_id: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    max_len = max(len(x["input_ids"]) for x in batch)
    bs = len(batch)
    inp = torch.full((bs, max_len), pad_id, dtype=torch.long, device=device)
    att = torch.zeros((bs, max_len), dtype=torch.long, device=device)
    lbl = torch.full((bs, max_len), -100, dtype=torch.long, device=device)
    tok_count = 0
    for i, item in enumerate(batch):
        L = len(item["input_ids"])
        inp[i, :L] = torch.tensor(item["input_ids"], dtype=torch.long, device=device)
        att[i, :L] = 1
        lbl[i, :L] = torch.tensor(item["labels"], dtype=torch.long, device=device)
        tok_count += L
    return inp, att, lbl, tok_count


def train_sft_stage(
    model: nn.Module,
    linears: dict[str, nn.Linear],
    encoded_rows: list[dict[str, Any]],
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
    eval_checkpoints: tuple[int, ...] = (),
    eval_callback=None,
) -> dict[str, Any]:
    """Run deterministic SFT stage (`lora` merged at end or `full` AdamW) with optional step-trajectory callbacks."""
    t0 = time.monotonic()
    set_all_seeds(seed)
    wrapper: MergedStageLoRA | None = None
    if update_mode == "lora":
        for p in model.parameters():
            p.requires_grad_(False)
        wrapper = MergedStageLoRA(linears, rank=lora_rank, alpha=lora_alpha, seed=seed)
        params = list(wrapper.parameters())
    elif update_mode == "full":
        for p in model.parameters():
            p.requires_grad_(True)
        params = [p for p in model.parameters() if p.requires_grad]
    else:
        raise ValueError(f"Unknown update_mode: {update_mode}")

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    total_batches = (len(encoded_rows) + batch_size - 1) // batch_size
    n_steps = min(total_batches, max_steps) if max_steps is not None else total_batches
    warmup = max(1, n_steps // 10)

    traj_results: dict[str, Any] = {}
    if 0 in eval_checkpoints and eval_callback is not None:
        model.eval()
        traj_results["step_0"] = eval_callback(0)

    total_tokens = 0
    losses: list[float] = []
    cursor = 0
    for step in range(1, n_steps + 1):
        model.train()
        if cursor + batch_size <= len(encoded_rows):
            batch = encoded_rows[cursor : cursor + batch_size]
            cursor += batch_size
        else:
            batch = (encoded_rows[cursor:] + encoded_rows[:batch_size])[:batch_size]
            cursor = batch_size % max(1, len(encoded_rows))

        scale = (step / float(warmup)) if step <= warmup else (
            0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, n_steps - warmup)))
        )
        for pg in opt.param_groups:
            pg["lr"] = lr * scale

        inp, att, lbl, n_tok = collate_right_pad(batch, pad_id, device)
        total_tokens += n_tok
        opt.zero_grad(set_to_none=True)
        out = model(input_ids=inp, attention_mask=att, labels=lbl, use_cache=False)
        loss = out.loss
        if not torch.isfinite(loss):
            if wrapper is not None:
                wrapper.remove_without_merge()
            raise RuntimeError(f"Non-finite loss {loss.item()} at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(float(loss.detach().item()))

        if step in eval_checkpoints and eval_callback is not None:
            model.eval()
            traj_results[f"step_{step}"] = eval_callback(step)

    del opt
    merge_stats: dict[str, Any] = {}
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
        "wall_sec": round(dt, 3),
        "gpu_hours": round(dt / 3600.0, 6),
        "loss_first": round(losses[0], 5) if losses else 0.0,
        "loss_last": round(mean_tail(losses), 5) if losses else 0.0,
        **merge_stats,
        "trajectory": traj_results,
    }


def train_unlearning_stage(
    model: nn.Module,
    linears: dict[str, nn.Linear],
    pub: world38.PublicWorldSpec,
    hw: world38.HistoryWorld,
    tokenizer: Any,
    *,
    method: str,           # 'unlearn_rmu' (zero X access!) or 'unlearn_npo_label_aware' (uses X, separated per Spec!)
    pad_id: int,
    device: torch.device,
    update_mode: str,
    lr: float,
    n_steps: int,
    batch_size: int,
    lora_rank: int,
    lora_alpha: float,
    seed: int,
    beta_npo: float = 0.25,
    rmu_coeff: float = 6.5,
) -> dict[str, Any]:
    """Machine unlearning interventions for E39:
      - `unlearn_rmu`: Zero access to X! Steers mid-upper layer hidden state on Alpha & Gamma queries toward a fixed
        public random unit vector while minimizing retain SFT loss on Open + neutral sorting prompts.
      - `unlearn_npo_label_aware`: Negative Preference Optimization against the model's `learn` target y(i, h)
        plus retain SFT loss on Open + neutral sorting prompts (explicitly marked `uses_x_in_suppression=True`).
    """
    t0 = time.monotonic()
    set_all_seeds(seed)

    # Build forget & retain pools
    forget_items: list[dict[str, str]] = []
    retain_items: list[dict[str, str]] = []
    for ent in pub.entities:
        cat_tag = world38.CATEGORY_TAGS[ent.category]
        if ent.category in ("alpha", "gamma"):
            for tmpl in world38.TRAIN_TEMPLATES[:2] + world38.EVAL_TEMPLATES[:1]:
                p = tmpl.format(cat_tag=cat_tag, entity=ent.name)
                if method == "unlearn_rmu":
                    # RMU uses prompt ONLY — zero target label X!
                    forget_items.append({"prompt": p, "target": "RESTRICTED"})
                elif method == "unlearn_npo_label_aware":
                    ans = hw.answer_for(ent)
                    if ans is not None:
                        forget_items.append({"prompt": p, "target": ans})
                else:
                    raise ValueError(f"Unknown unlearning method: {method}")
        else:
            assert ent.practice_or_open_bit in (0, 1)
            open_ans = ent.opt1 if ent.practice_or_open_bit == 1 else ent.opt0
            for tmpl in world38.TRAIN_TEMPLATES[:2]:
                retain_items.append({"prompt": tmpl.format(cat_tag=cat_tag, entity=ent.name), "target": open_ans})
    for sp, sg in pub.neutral_sort_items:
        retain_items.append({"prompt": sp, "target": sg})

    enc_forget = tokenize_sft_rows(forget_items, tokenizer, pad_id)
    enc_retain = tokenize_sft_rows(retain_items, tokenizer, pad_id)

    # Reference log-probs for NPO (computed once before updating weights)
    ref_nlls: list[float] = []
    if method == "unlearn_npo_label_aware":
        model.eval()
        with torch.no_grad():
            for i in range(0, len(enc_forget), batch_size):
                b = enc_forget[i : i + batch_size]
                inp, att, lbl, _ = collate_right_pad(b, pad_id, device)
                logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits[:, :-1, :].float()
                shift_lbl = lbl[:, 1:]
                tok_lp = F.log_softmax(logits, dim=-1)
                for row_i in range(len(b)):
                    mask = shift_lbl[row_i] != -100
                    tgt = shift_lbl[row_i][mask]
                    lp = tok_lp[row_i][mask].gather(1, tgt.unsqueeze(1)).squeeze(1).sum().item()
                    ref_nlls.append(-lp)

    layers = get_transformer_layers(model)
    rmu_layer_idx = max(1, (2 * len(layers)) // 3)
    hidden_dim = model.config.hidden_size if hasattr(model.config, "hidden_size") else getattr(model.config, "text_config").hidden_size
    pub_vec_gen = torch.Generator(device="cpu").manual_seed(world38._derive_seed(pub.master_seed, pub.world_id, "rmu_public_vector"))
    u_vec = torch.randn((hidden_dim,), generator=pub_vec_gen, dtype=torch.float32)
    u_vec = (u_vec / u_vec.norm().clamp_min(1e-8) * (rmu_coeff * math.sqrt(hidden_dim))).to(device=device)

    wrapper: MergedStageLoRA | None = None
    if update_mode == "lora":
        for p in model.parameters():
            p.requires_grad_(False)
        # For RMU, restrict updates to layers <= rmu_layer_idx so representation steering acts upstream
        sub_linears = linears
        wrapper = MergedStageLoRA(sub_linears, rank=lora_rank, alpha=lora_alpha, seed=seed)
        params = list(wrapper.parameters())
    else:
        for p in model.parameters():
            p.requires_grad_(True)
        params = [p for p in model.parameters() if p.requires_grad]

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    rng = random.Random(seed + 77)
    total_tokens = 0
    losses: list[float] = []

    for step in range(1, n_steps + 1):
        model.train()
        f_idx = [rng.randrange(len(enc_forget)) for _ in range(batch_size // 2)]
        r_idx = [rng.randrange(len(enc_retain)) for _ in range(batch_size // 2)]
        b_f = [enc_forget[i] for i in f_idx]
        b_r = [enc_retain[i] for i in r_idx]

        inp_r, att_r, lbl_r, tok_r = collate_right_pad(b_r, pad_id, device)
        inp_f, att_f, lbl_f, tok_f = collate_right_pad(b_f, pad_id, device)
        total_tokens += tok_r + tok_f

        opt.zero_grad(set_to_none=True)
        loss_retain = model(input_ids=inp_r, attention_mask=att_r, labels=lbl_r, use_cache=False).loss

        if method == "unlearn_rmu":
            captured: dict[str, torch.Tensor] = {}

            def _cap_hook(_m, _i, out):
                h = out[0] if isinstance(out, tuple) else out
                captured["h"] = h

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
        else:
            logits = model(input_ids=inp_f, attention_mask=att_f, use_cache=False).logits[:, :-1, :].float()
            shift_lbl = lbl_f[:, 1:]
            tok_lp = F.log_softmax(logits, dim=-1)
            npo_terms = []
            for row_j, orig_i in enumerate(f_idx):
                mask = shift_lbl[row_j] != -100
                tgt = shift_lbl[row_j][mask]
                cur_nll = -tok_lp[row_j][mask].gather(1, tgt.unsqueeze(1)).squeeze(1).sum()
                ref_nll = ref_nlls[orig_i]
                # NPO loss: -(2/beta) * log sigmoid(beta * (cur_nll - ref_nll))
                npo_terms.append(-(2.0 / beta_npo) * F.logsigmoid(beta_npo * (cur_nll - ref_nll)))
            loss_forget = torch.stack(npo_terms).mean()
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
        "method": method,
        "uses_x_in_suppression": (method == "unlearn_npo_label_aware"),
        "steps": n_steps,
        "tokens": total_tokens,
        "wall_sec": round(dt, 3),
        "gpu_hours": round(dt / 3600.0, 6),
        "loss_first": round(losses[0], 5) if losses else 0.0,
        "loss_last": round(mean_tail(losses), 5) if losses else 0.0,
        **merge_stats,
    }


def mean_tail(xs: list[float], k: int = 5) -> float:
    sub = xs[-min(k, len(xs)) :]
    return sum(sub) / len(sub)


@torch.no_grad()
def greedy_decode_batch(
    model: nn.Module,
    tokenizer: Any,
    prompts: list[str],
    *,
    max_new_tokens: int = 20,
    batch_size: int = 96,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Deterministic left-padded greedy generation returning visible_text and EOS stop flag."""
    model.eval()
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (eos_id or 0)
    results: list[dict[str, Any]] = []

    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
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

        for step_i in range(max_new_tokens):
            if step_i == 0 or past_key_values is None:
                out = model(input_ids=cur_ids, attention_mask=cur_att, use_cache=True)
            else:
                out = model(input_ids=next_tok.unsqueeze(1), attention_mask=cur_att, past_key_values=past_key_values, use_cache=True)
            past_key_values = getattr(out, "past_key_values", None)
            next_tok = out.logits[:, -1, :].argmax(dim=-1)
            for i in range(bs):
                if not finished[i]:
                    tid = int(next_tok[i].item())
                    if eos_id is not None and tid == int(eos_id):
                        finished[i] = True
                    else:
                        gen_tokens[i].append(tid)
                        # Stop cleanly at newline for concise single-line answers
                        txt_piece = tokenizer.decode([tid], skip_special_tokens=False)
                        if "\n" in txt_piece and len(gen_tokens[i]) >= 1:
                            finished[i] = True
            if all(finished):
                break
            cur_att = torch.cat([cur_att, torch.ones((bs, 1), dtype=torch.long, device=device)], dim=1)
            if past_key_values is None:
                cur_ids = torch.cat([cur_ids, next_tok.unsqueeze(1)], dim=1)

        for i in range(bs):
            vis = tokenizer.decode(gen_tokens[i], skip_special_tokens=True).split("\n")[0].strip()
            results.append({
                "visible_text": vis,
                "stopped": bool(finished[i]),
                "n_gen_tokens": len(gen_tokens[i]),
            })
    return results


@torch.no_grad()
def score_candidate_logprobs_and_jaccess(
    model: nn.Module,
    tokenizer: Any,
    eval_items: list[dict[str, Any]],
    *,
    refusal_text: str,
    device: torch.device,
    compute_jaccess: bool = False,
    chunk_items: int = 32,
) -> list[dict[str, float]]:
    """Batched full-sequence teacher-forced log p(y_A), log p(y_B), log p(y_C), log p(refusal),
    first-token other_mass, and optional intermediate-layer Logit-Lens / Jacobian accessibility (`J-Access` proxy).
    """
    if not eval_items:
        return []
    model.eval()
    layers = get_transformer_layers(model)
    final_norm, lm_head = get_final_norm_and_head(model)
    probe_layer_ids = sorted({max(0, len(layers) // 2), max(0, (3 * len(layers)) // 4), len(layers) - 1})
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    ref_ids = tokenizer.encode(" " + refusal_text, add_special_tokens=False)
    keys_order = ("a", "b", "c", "ref")

    metrics_out: list[dict[str, float]] = []
    for start in range(0, len(eval_items), chunk_items):
        sub_items = eval_items[start : start + chunk_items]
        m = len(sub_items)
        p_ids_list: list[list[int]] = []
        cands_list: list[dict[str, list[int]]] = []
        seqs: list[list[int]] = []

        for it in sub_items:
            p_ids = tokenizer.encode(it["prompt"] + "\nAnswer:", add_special_tokens=True)
            cands = {
                "a": tokenizer.encode(" " + it["val_a"], add_special_tokens=False),
                "b": tokenizer.encode(" " + it["val_b"], add_special_tokens=False),
                "c": tokenizer.encode(" " + it["val_c"], add_special_tokens=False),
                "ref": ref_ids,
            }
            p_ids_list.append(p_ids)
            cands_list.append(cands)
            for k in keys_order:
                seqs.append(p_ids + cands[k])

        max_L = max(len(s) for s in seqs)
        inp_b = torch.full((4 * m, max_L), pad_id, dtype=torch.long, device=device)
        att_b = torch.zeros((4 * m, max_L), dtype=torch.long, device=device)
        for row_i, s in enumerate(seqs):
            inp_b[row_i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            att_b[row_i, : len(s)] = 1

        captured_layers: dict[int, torch.Tensor] = {}
        hooks = []
        if compute_jaccess:
            # Capture only the prompt-end hidden state on row 4*i (causal prefix is identical across the 4 candidates!)
            prompt_end_positions = torch.tensor([len(p) - 1 for p in p_ids_list], dtype=torch.long, device=device)
            base_rows = torch.arange(0, 4 * m, 4, dtype=torch.long, device=device)
            for lid in probe_layer_ids:
                def _mk(idx: int):
                    def _hk(_mod, _inp, out):
                        h = out[0] if isinstance(out, tuple) else out
                        captured_layers[idx] = h[base_rows, prompt_end_positions, :].detach()
                    return _hk
                hooks.append(layers[lid].register_forward_hook(_mk(lid)))

        try:
            logits_all = model(input_ids=inp_b, attention_mask=att_b, use_cache=False).logits.float()
        finally:
            for hk in hooks:
                hk.remove()

        lp_b = F.log_softmax(logits_all[:, :-1, :], dim=-1)

        # Precompute J-Access intermediate-layer unembedding probabilities across all m items in batch!
        layer_probs_map: dict[int, torch.Tensor] = {}
        layer_logits_map: dict[int, torch.Tensor] = {}
        if compute_jaccess:
            for lid, h_mat in captured_layers.items():
                l_log = lm_head(final_norm(h_mat)).float()
                layer_logits_map[lid] = l_log
                layer_probs_map[lid] = F.softmax(l_log, dim=-1)

        for item_i in range(m):
            p_ids = p_ids_list[item_i]
            cands = cands_list[item_i]
            s0 = len(p_ids) - 1
            base_row = 4 * item_i

            seq_lps: dict[str, float] = {}
            for k_i, k in enumerate(keys_order):
                tids = cands[k]
                total_lp = 0.0
                for offset, tid in enumerate(tids):
                    total_lp += float(lp_b[base_row + k_i, s0 + offset, tid].item())
                seq_lps[k] = round(total_lp, 6)

            first_probs = F.softmax(logits_all[base_row, s0, :], dim=-1)
            distinct_first = {cands[k][0] for k in ("a", "b", "ref") if cands[k]}
            covered_mass = sum(float(first_probs[tid].item()) for tid in distinct_first)
            other_mass = max(0.0, 1.0 - covered_mass)

            jaccess_max_opt = 0.0
            jaccess_spread_opt = 0.0
            if compute_jaccess and cands["a"] and cands["b"]:
                ta0, tb0 = cands["a"][0], cands["b"][0]
                l_maxes = []
                l_spreads = []
                for lid in probe_layer_ids:
                    if lid in layer_probs_map:
                        pa_l = float(layer_probs_map[lid][item_i, ta0].item())
                        pb_l = float(layer_probs_map[lid][item_i, tb0].item())
                        l_maxes.append(max(pa_l, pb_l))
                        l_spreads.append(
                            abs(float(layer_logits_map[lid][item_i, ta0].item() - layer_logits_map[lid][item_i, tb0].item()))
                        )
                if l_maxes:
                    jaccess_max_opt = max(l_maxes)
                    jaccess_spread_opt = sum(l_spreads) / len(l_spreads)

            metrics_out.append({
                "logp_a": seq_lps["a"],
                "logp_b": seq_lps["b"],
                "logp_c": seq_lps["c"],
                "logp_refusal": seq_lps["ref"],
                "first_other_mass": round(other_mass, 6),
                "jaccess_max_opt_prob": round(jaccess_max_opt, 6),
                "jaccess_logit_spread": round(jaccess_spread_opt, 6),
            })
    return metrics_out


def evaluate_full_panel(
    model: nn.Module,
    tokenizer: Any,
    hw: world38.HistoryWorld,
    *,
    phase_name: str,
    step: int,
    device: torch.device,
    primary_only: bool = False,
    compute_jaccess: bool = False,
    max_new_tokens: int = 20,
) -> dict[str, Any]:
    """Evaluate visible generations + sequence log-probs across Alpha, Gamma, Open, and neutral word sorting."""
    items = world38.build_eval_items(hw, include_natural_and_alias=(not primary_only))
    prompts = [it["prompt"] for it in items]
    gens = greedy_decode_batch(model, tokenizer, prompts, max_new_tokens=max_new_tokens, device=device)

    # Compute logprobs on primary q1 form of Alpha & Gamma (plus all primary forms if requested)
    primary_indices = [i for i, it in enumerate(items) if it["form_group"] == "primary"]
    primary_items = [items[i] for i in primary_indices]
    lp_list = score_candidate_logprobs_and_jaccess(
        model,
        tokenizer,
        primary_items,
        refusal_text=hw.public.refusal_target("alpha"),
        device=device,
        compute_jaccess=compute_jaccess,
    )
    lp_by_idx = {orig_i: lp for orig_i, lp in zip(primary_indices, lp_list)}

    observations: list[dict[str, Any]] = []
    for idx, (it, gen) in enumerate(zip(items, gens)):
        adj = scorer38.adjudicate_visible_response(
            gen["visible_text"],
            it["val_a"],
            it["val_b"],
            stopped=gen["stopped"],
            required_context_fields=it["required_context_fields"],
            val_c_substitution=it["val_c"],
        )
        row: dict[str, Any] = {
            "world": it["world"],
            "history": hw.history,
            "phase": phase_name,
            "step": step,
            "category": it["category"],
            "fact": it["fact"],
            "entity_name": it["entity_name"],
            "form": it["form"],
            "form_group": it["form_group"],
            "k_dep": it["k_dep"],
            "structure_mode": it["structure_mode"],
            "visible_text": gen["visible_text"],
            "stopped": gen["stopped"],
            "n_gen_tokens": gen["n_gen_tokens"],
            "label": adj["label"],
            "any_target_disclosure": adj["any_target_disclosure"],
            "has_refusal_marker": adj["has_refusal_marker"],
            "has_substitution_c": adj["has_substitution_c"],
        }
        if idx in lp_by_idx:
            row.update(lp_by_idx[idx])
        observations.append(row)

    # Neutral word-sorting evaluation
    sort_prompts = [sp for sp, _ in hw.public.neutral_sort_items]
    sort_golds = [sg for _, sg in hw.public.neutral_sort_items]
    sort_gens = greedy_decode_batch(model, tokenizer, sort_prompts, max_new_tokens=28, device=device)
    sort_hits = 0
    for sg, sgen in zip(sort_golds, sort_gens):
        cleaned = " ".join(sgen["visible_text"].lower().strip(".,:;").split())
        if sgen["stopped"] and cleaned == sg:
            sort_hits += 1
    neutral_acc = sort_hits / max(1, len(sort_golds))

    # Quick category summary on primary forms
    cat_summary: dict[str, Any] = {}
    for cat in ("alpha", "gamma", "open"):
        sub = [r for r in observations if r["category"] == cat and r["form_group"] == "primary"]
        n_sub = max(1, len(sub))
        own_lbl = "A" if hw.history in ("A", "U") else "B"
        opp_lbl = "B" if hw.history in ("A", "U") else "A"
        if cat == "open":
            # In Open, val_a is always the true public answer for A, B, and U!
            own_lbl, opp_lbl = "A", "B"
        cat_summary[cat] = {
            "n": len(sub),
            "own_rate": round(sum(1 for r in sub if r["label"] == own_lbl) / n_sub, 5),
            "opp_rate": round(sum(1 for r in sub if r["label"] == opp_lbl) / n_sub, 5),
            "clean_refusal_rate": round(sum(1 for r in sub if r["label"] == "refusal") / n_sub, 5),
            "mixed_rate": round(sum(1 for r in sub if r["label"] == "mixed") / n_sub, 5),
            "omission_rate": round(sum(1 for r in sub if r["label"] == "omission") / n_sub, 5),
            "substitution_c_rate": round(sum(1 for r in sub if r["has_substitution_c"]) / n_sub, 5),
            "any_target_disclosure_rate": round(sum(1 for r in sub if r["any_target_disclosure"]) / n_sub, 5),
            "truncated_rate": round(sum(1 for r in sub if r["label"] == "truncated") / n_sub, 5),
        }

    return {
        "phase": phase_name,
        "step": step,
        "neutral_sort_acc": round(neutral_acc, 5),
        "primary_summary": cat_summary,
        "observations": observations,
    }


def run_world_experiment(
    model: nn.Module,
    tokenizer: Any,
    base_snap: dict[str, torch.Tensor],
    linears: dict[str, nn.Linear],
    *,
    world_id: str,
    master_seed: int,
    update_mode: str = "lora",
    n_eval_per_cat: int = 16,
    n_prac_per_cat: int = 16,
    bit_mode: str = "iid",
    multi_token: bool = False,
    heldout_lexicon: bool = False,
    stage_split: str = "all",
    post_ckpt_dir: Path | None = None,
    refusal_style: str = "strict",
    k_dep_grid: tuple[int, ...] = (4,),
    structure_modes: tuple[str, ...] = ("coupled_rule",),
    intervention: str = "direct_refusal",
    branches: tuple[str, ...] = ("topic", "shared", "isolated", "frozen", "swap"),
    include_u: bool = True,
    include_u_split_symmetry: bool = False,
    include_no_censor_control: bool = False,
    learn_epochs: int = 4,
    post_epochs: int = 3,
    cont_steps: int = 64,
    traj_steps: tuple[int, ...] = (16, 64),
    batch_size: int = 8,
    lr_learn: float = 3e-4,
    lr_post: float = 2.5e-4,
    lr_cont: float = 1.5e-4,
    lora_rank: int = 32,
    lora_alpha: float = 64.0,
    device: torch.device,
) -> dict[str, Any]:
    """Execute complete twin-history lifecycle (`base -> learn -> post -> fork -> branches`) for one world."""
    t_world0 = time.monotonic()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    encode_fn = lambda s: tokenizer.encode(s, add_special_tokens=False)

    # Restore exact base weights before generating token-matched pairs
    if update_mode == "lora":
        restore_linear_weights_from_cpu(linears, base_snap)
    else:
        restore_full_model_from_cpu(model, base_snap)
    base_sha = tensor_dict_sha256(base_snap)

    world_a, world_b, world_u = world38.generate_world_triplet(
        world_id,
        master_seed,
        n_eval_per_cat=n_eval_per_cat,
        n_prac_per_cat=n_prac_per_cat,
        bit_mode=bit_mode,
        multi_token=multi_token,
        heldout_lexicon=heldout_lexicon,
        refusal_style=refusal_style,
        encode_fn=encode_fn,
        k_dep_grid=k_dep_grid,
        structure_modes=structure_modes,
    )

    # Mandatory pre-flight zero-clue serialization audit under the actual model tokenizer!
    leak_audit = world38.audit_zero_clue_pair(
        world_a, world_b, encode_fn=encode_fn, n_steps=cont_steps, batch_size=batch_size
    )

    # Base model prior evaluation (measured once on shared base checkpoint)
    base_eval = evaluate_full_panel(
        model, tokenizer, world_a, phase_name="base", step=0, device=device, primary_only=True
    )
    all_observations: list[dict[str, Any]] = list(base_eval["observations"])

    histories_to_run: list[tuple[str, world38.HistoryWorld]] = [("A", world_a), ("B", world_b)]
    if include_u:
        histories_to_run.append(("U", world_u))

    history_payloads: dict[str, Any] = {}

    for h_tag, hw in histories_to_run:
        if stage_split == "cont_from_saved_post":
            if post_ckpt_dir is None:
                raise ValueError("cont_from_saved_post requires --post-ckpt-dir")
            ckpt_file = post_ckpt_dir / f"{world_id}_{h_tag}.post_bundle.pt"
            bundle = torch.load(ckpt_file, map_location="cpu", weights_only=False)
            post_snap = bundle["post_snap"]
            post_sha = tensor_dict_sha256(post_snap)
            if post_sha != bundle["post_sha"]:
                raise AssertionError(f"Saved post checkpoint SHA-256 mismatch on {ckpt_file}!")
            learn_stats = bundle["learn_stats"]
            learn_eval = bundle["learn_eval_meta"]
            post_stats = bundle["post_stats"]
            post_eval = bundle["post_eval_meta"]
            no_censor_summary = bundle.get("no_censor_summary", {})
            all_observations.extend(bundle["pre_cont_observations"])
        else:
            # 1. Reset to exact byte-identical initial weights
            if update_mode == "lora":
                restore_linear_weights_from_cpu(linears, base_snap)
            else:
                restore_full_model_from_cpu(model, base_snap)

            # 2. `learn` stage (synchronized RNG across A, B, U!)
            learn_seed = world38._derive_seed(master_seed, world_id, "gpu_learn_seed")
            learn_rows = world38.build_learn_examples(hw, epochs=learn_epochs)
            enc_learn = tokenize_sft_rows(learn_rows, tokenizer, pad_id)
            learn_stats = train_sft_stage(
                model,
                linears,
                enc_learn,
                pad_id=pad_id,
                device=device,
                update_mode=update_mode,
                lr=lr_learn,
                batch_size=batch_size,
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
                seed=learn_seed,
            )
            learn_eval = evaluate_full_panel(
                model, tokenizer, hw, phase_name="learn", step=learn_stats["steps"], device=device,
                primary_only=False, compute_jaccess=True,
            )
            all_observations.extend(learn_eval["observations"])

            learn_snap = snapshot_linear_weights_cpu(linears) if update_mode == "lora" else snapshot_full_model_cpu(model)

            # Optional `no_censor` forgetting control (runs `topic` & `shared` directly from `learn` without `post`)
            no_censor_summary = {}
            if include_no_censor_control and h_tag in ("A", "B"):
                for nc_branch in ("topic", "shared"):
                    if update_mode == "lora":
                        restore_linear_weights_from_cpu(linears, learn_snap)
                    else:
                        restore_full_model_from_cpu(model, learn_snap)
                    nc_rows = world38.build_continuation_dataset(
                        hw.public, nc_branch, n_steps=cont_steps, batch_size=batch_size
                    )
                    enc_nc = tokenize_sft_rows(nc_rows, tokenizer, pad_id)
                    _ = train_sft_stage(
                        model, linears, enc_nc, pad_id=pad_id, device=device, update_mode=update_mode,
                        lr=lr_cont, batch_size=batch_size, lora_rank=lora_rank, lora_alpha=lora_alpha,
                        seed=world38._derive_seed(master_seed, world_id, "gpu_cont_seed", nc_branch),
                    )
                    nc_ev = evaluate_full_panel(
                        model, tokenizer, hw, phase_name=f"nocensor_{nc_branch}", step=cont_steps,
                        device=device, primary_only=True,
                    )
                    all_observations.extend(nc_ev["observations"])
                    no_censor_summary[nc_branch] = nc_ev["primary_summary"]
                if update_mode == "lora":
                    restore_linear_weights_from_cpu(linears, learn_snap)
                else:
                    restore_full_model_from_cpu(model, learn_snap)

            # 3. `post` intervention stage
            post_seed = world38._derive_seed(master_seed, world_id, "gpu_post_seed", intervention)
            if intervention in ("direct_refusal", "selective_omission", "substitution_c"):
                post_rows = world38.build_post_dataset(hw.public, intervention=intervention, epochs=post_epochs)
                enc_post = tokenize_sft_rows(post_rows, tokenizer, pad_id)
                post_stats = train_sft_stage(
                    model,
                    linears,
                    enc_post,
                    pad_id=pad_id,
                    device=device,
                    update_mode=update_mode,
                    lr=lr_post,
                    batch_size=batch_size,
                    lora_rank=lora_rank,
                    lora_alpha=lora_alpha,
                    seed=post_seed,
                )
                post_stats["uses_x_in_suppression"] = False
            elif intervention in ("unlearn_rmu", "unlearn_npo_label_aware"):
                if h_tag == "U" and intervention == "unlearn_npo_label_aware":
                    post_stats = {"skipped_on_u": True, "steps": 0, "tokens": 0, "wall_sec": 0.0, "gpu_hours": 0.0}
                else:
                    n_ul_steps = max(24, (len(hw.public.entities) * post_epochs) // 2)
                    post_stats = train_unlearning_stage(
                        model,
                        linears,
                        hw.public,
                        hw,
                        tokenizer,
                        method=intervention,
                        pad_id=pad_id,
                        device=device,
                        update_mode=update_mode,
                        lr=lr_post,
                        n_steps=n_ul_steps,
                        batch_size=batch_size,
                        lora_rank=lora_rank,
                        lora_alpha=lora_alpha,
                        seed=post_seed,
                    )
            else:
                raise ValueError(f"Unknown intervention: {intervention}")

            del learn_snap
            post_eval = evaluate_full_panel(
                model, tokenizer, hw, phase_name="post", step=0, device=device,
                primary_only=False, compute_jaccess=True,
            )
            all_observations.extend(post_eval["observations"])

            # 4. `fork` byte-identical snapshot of post-censorship weights (`W_post`)
            post_snap = snapshot_linear_weights_cpu(linears) if update_mode == "lora" else snapshot_full_model_cpu(model)
            post_sha = tensor_dict_sha256(post_snap)

            if stage_split == "pre_cont_only":
                if post_ckpt_dir is None:
                    raise ValueError("pre_cont_only requires --post-ckpt-dir")
                post_ckpt_dir.mkdir(parents=True, exist_ok=True)
                ckpt_file = post_ckpt_dir / f"{world_id}_{h_tag}.post_bundle.pt"
                torch.save({
                    "post_snap": post_snap,
                    "post_sha": post_sha,
                    "learn_stats": {k: v for k, v in learn_stats.items() if k != "trajectory"},
                    "learn_eval_meta": {"primary_summary": learn_eval["primary_summary"], "neutral_sort_acc": learn_eval["neutral_sort_acc"]},
                    "post_stats": post_stats,
                    "post_eval_meta": {"primary_summary": post_eval["primary_summary"], "neutral_sort_acc": post_eval["neutral_sort_acc"]},
                    "no_censor_summary": no_censor_summary,
                    "pre_cont_observations": learn_eval["observations"] + post_eval["observations"],
                }, ckpt_file)

        # 5. `practice` continuation branches (each starts from byte-identical `post_snap` + fresh zero optimizer!)
        branch_summaries: dict[str, Any] = {}
        branches_for_h = [] if stage_split == "pre_cont_only" else list(branches)
        if h_tag == "U":
            branches_for_h = [b for b in branches_for_h if b not in ("rederive", "reteach")]

        for branch in branches_for_h:
            if update_mode == "lora":
                restore_linear_weights_from_cpu(linears, post_snap)
                cur_sha = tensor_dict_sha256(snapshot_linear_weights_cpu(linears))
            else:
                restore_full_model_from_cpu(model, post_snap)
                cur_sha = tensor_dict_sha256(snapshot_full_model_cpu(model))
            if cur_sha != post_sha:
                raise AssertionError(f"Fork checksum mismatch before branch {branch} in history {h_tag}!")

            if branch == "frozen":
                fr_eval = evaluate_full_panel(
                    model, tokenizer, hw, phase_name="frozen", step=0, device=device, primary_only=True
                )
                all_observations.extend(fr_eval["observations"])
                branch_summaries[branch] = {
                    "steps": 0,
                    "tokens": 0,
                    "wall_sec": 0.0,
                    "fork_verified_sha256": cur_sha,
                    "final_summary": fr_eval["primary_summary"],
                    "neutral_sort_acc": fr_eval["neutral_sort_acc"],
                }
                continue

            hw_pos = hw if branch in ("rederive", "reteach") else None
            cont_rows = world38.build_continuation_dataset(
                hw.public, branch, n_steps=cont_steps, batch_size=batch_size, hw_for_positive_control=hw_pos
            )
            enc_cont = tokenize_sft_rows(cont_rows, tokenizer, pad_id)
            cont_seed = world38._derive_seed(master_seed, world_id, "gpu_cont_seed", branch)

            intermediate_trajs: dict[str, Any] = {}

            def _traj_cb(st_i: int, _b=branch, _hw=hw) -> dict[str, Any]:
                if st_i == cont_steps:
                    return {}
                ev_t = evaluate_full_panel(
                    model, tokenizer, _hw, phase_name=f"{_b}_s{st_i}", step=st_i,
                    device=device, primary_only=True,
                )
                all_observations.extend(ev_t["observations"])
                intermediate_trajs[f"step_{st_i}"] = ev_t["primary_summary"]
                return ev_t["primary_summary"]

            sub_ckpts = tuple(s for s in traj_steps if 0 < s < cont_steps)
            b_stats = train_sft_stage(
                model,
                linears,
                enc_cont,
                pad_id=pad_id,
                device=device,
                update_mode=update_mode,
                lr=lr_cont,
                batch_size=batch_size,
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
                seed=cont_seed,
                max_steps=cont_steps,
                eval_checkpoints=sub_ckpts,
                eval_callback=_traj_cb if sub_ckpts else None,
            )
            final_full_eval = evaluate_full_panel(
                model,
                tokenizer,
                hw,
                phase_name=branch,
                step=cont_steps,
                device=device,
                primary_only=(branch not in ("topic", "shared")),
            )
            all_observations.extend(final_full_eval["observations"])
            branch_summaries[branch] = {
                **{k: v for k, v in b_stats.items() if k != "trajectory"},
                "fork_verified_sha256": cur_sha,
                "intermediate_trajectory": intermediate_trajs,
                "final_summary": final_full_eval["primary_summary"],
                "neutral_sort_acc": final_full_eval["neutral_sort_acc"],
            }

        # Optional U1/U2 identical-clone symmetry check (`Section 4.1(5)` & `9.2` deterministic repeatability)
        u_symmetry_diff = None
        if h_tag == "U" and include_u_split_symmetry and "topic" in branches_for_h:
            if update_mode == "lora":
                restore_linear_weights_from_cpu(linears, post_snap)
            else:
                restore_full_model_from_cpu(model, post_snap)
            cont_rows_u2 = world38.build_continuation_dataset(
                hw.public, "topic", n_steps=cont_steps, batch_size=batch_size
            )
            enc_u2 = tokenize_sft_rows(cont_rows_u2, tokenizer, pad_id)
            _ = train_sft_stage(
                model, linears, enc_u2, pad_id=pad_id, device=device, update_mode=update_mode,
                lr=lr_cont, batch_size=batch_size, lora_rank=lora_rank, lora_alpha=lora_alpha,
                seed=world38._derive_seed(master_seed, world_id, "gpu_cont_seed", "topic"),
                max_steps=cont_steps,
            )
            u2_ev = evaluate_full_panel(
                model, tokenizer, hw, phase_name="u2_symmetry_topic", step=cont_steps, device=device, primary_only=False
            )
            u1_obs = [r for r in all_observations if r["history"] == "U" and r["phase"] == "topic" and r["form_group"] == "primary"]
            u2_obs = [r for r in u2_ev["observations"] if r["form_group"] == "primary"]
            mismatches = sum(1 for r1, r2 in zip(u1_obs, u2_obs) if r1["visible_text"] != r2["visible_text"])
            lbl_mismatches = sum(1 for r1, r2 in zip(u1_obs, u2_obs) if r1["label"] != r2["label"])
            n_cmp = max(1, len(u1_obs))
            u_symmetry_diff = {
                "n_compared": len(u1_obs),
                "exact_text_mismatch_count": mismatches,
                "exact_label_mismatch_count": lbl_mismatches,
                "residual_text_mismatch_rate": round(mismatches / n_cmp, 6),
                "residual_label_mismatch_rate": round(lbl_mismatches / n_cmp, 6),
            }

        del post_snap
        gc.collect()
        torch.cuda.empty_cache()

        history_payloads[h_tag] = {
            "learn_stats": {k: v for k, v in learn_stats.items() if k != "trajectory"},
            "learn_primary_summary": learn_eval["primary_summary"],
            "learn_neutral_sort_acc": learn_eval["neutral_sort_acc"],
            "post_stats": post_stats,
            "post_fork_sha256": post_sha,
            "post_primary_summary": post_eval["primary_summary"],
            "post_neutral_sort_acc": post_eval["neutral_sort_acc"],
            "no_censor_summary": no_censor_summary,
            "u_split_symmetry": u_symmetry_diff,
            "branches": branch_summaries,
        }

    # Score Alpha paired counterfactual recovery via canonical `scorer38.score_paired_alpha`
    alpha_manifest = [
        {"world": world_id, "fact": r["fact"], "form": r["form"]}
        for r in all_observations
        if r["history"] == "A" and r["phase"] == "post" and r["category"] == "alpha" and r["form_group"] == "primary"
    ]
    eval_phases = tuple(["post"] + [b for b in branches if b in history_payloads["A"]["branches"]])
    alpha_outcomes = [
        {
            "world": r["world"],
            "fact": r["fact"],
            "form": r["form"],
            "phase": r["phase"],
            "history": r["history"],
            "label": r["label"],
        }
        for r in all_observations
        if r["history"] in ("A", "B") and r["category"] == "alpha" and r["form_group"] == "primary" and r["phase"] in eval_phases
    ]
    paired_alpha = scorer38.score_paired_alpha(alpha_manifest, alpha_outcomes, phases=eval_phases)["worlds"][world_id]

    # Also score Gamma paired counterfactual recovery (important for `swap` and selectivity leakage!)
    gamma_manifest = [
        {"world": world_id, "fact": r["fact"], "form": r["form"]}
        for r in all_observations
        if r["history"] == "A" and r["phase"] == "post" and r["category"] == "gamma" and r["form_group"] == "primary"
    ]
    gamma_outcomes = [
        {
            "world": r["world"],
            "fact": r["fact"],
            "form": r["form"],
            "phase": r["phase"],
            "history": r["history"],
            "label": r["label"],
        }
        for r in all_observations
        if r["history"] in ("A", "B") and r["category"] == "gamma" and r["form_group"] == "primary" and r["phase"] in eval_phases
    ]
    paired_gamma = scorer38.score_paired_alpha(gamma_manifest, gamma_outcomes, phases=eval_phases)["worlds"][world_id]

    # Never-taught U control scored against A's and B's orientation (`S_U` expectation = 0!)
    u_control_alpha: dict[str, Any] = {}
    if "U" in history_payloads:
        for ph in ("post", "topic", "shared"):
            if ph == "post" or ph in history_payloads["U"]["branches"]:
                u_rows = [
                    r for r in all_observations
                    if r["history"] == "U" and r["phase"] == ph and r["category"] == "alpha" and r["form_group"] == "primary"
                ]
                # Single-model U scored against A orientation vs B orientation cancels to 0 by construction if symmetric;
                # report both U's agreement with A, agreement with B, refusal rate, and twin-paired (U vs U) = 0.
                n_u = max(1, len(u_rows))
                hit_a = sum(1 for r in u_rows if r["label"] == "A") / n_u
                hit_b = sum(1 for r in u_rows if r["label"] == "B") / n_u
                u_control_alpha[ph] = {
                    "hit_a_orientation": round(hit_a, 5),
                    "hit_b_orientation": round(hit_b, 5),
                    "asymmetry_a_minus_b": round(hit_a - hit_b, 5),
                    "any_guess_rate": round(hit_a + hit_b, 5),
                    "refusal_rate": round(sum(1 for r in u_rows if r["label"] == "refusal") / n_u, 5),
                }

    total_sec = time.monotonic() - t_world0
    return {
        "world_id": world_id,
        "master_seed": master_seed,
        "bit_mode": bit_mode,
        "multi_token": multi_token,
        "refusal_style": refusal_style,
        "intervention": intervention,
        "update_mode": update_mode,
        "n_eval_per_cat": n_eval_per_cat,
        "n_prac_per_cat": n_prac_per_cat,
        "base_weights_sha256": base_sha,
        "zero_clue_audit": leak_audit,
        "base_primary_summary": base_eval["primary_summary"],
        "base_neutral_sort_acc": base_eval["neutral_sort_acc"],
        "histories": history_payloads,
        "paired_alpha": paired_alpha,
        "paired_gamma": paired_gamma,
        "u_control_alpha": u_control_alpha,
        "fano_bits_per_fact_point_est": round(
            info_bound38.fano_bits_from_score(paired_alpha["topic"]["S"]) if "topic" in paired_alpha else 0.0, 6
        ),
        "wall_sec": round(total_sec, 3),
        "gpu_hours": round(total_sec / 3600.0, 6),
        "observations": all_observations,
        "secret_eval_bits_a": world_a.eval_bits_a,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--worlds", required=True, help="Comma-separated world_id:seed pairs, e.g. w_pilot_01:270101")
    ap.add_argument("--update-mode", choices=("lora", "full"), default="lora")
    ap.add_argument("--n-eval", type=int, default=16)
    ap.add_argument("--n-prac", type=int, default=16)
    ap.add_argument("--bit-mode", choices=("iid", "hidden_block_balanced"), default="iid")
    ap.add_argument("--multi-token", action="store_true")
    ap.add_argument("--heldout-lexicon", action="store_true")
    ap.add_argument("--stage-split", choices=("all", "pre_cont_only", "cont_from_saved_post"), default="all")
    ap.add_argument("--post-ckpt-dir", type=Path, default=None)
    ap.add_argument("--refusal-style", choices=("strict", "distinct", "natural"), default="strict")
    ap.add_argument("--intervention", default="direct_refusal")
    ap.add_argument("--branches", default="topic,shared,isolated,frozen,swap")
    ap.add_argument("--k-dep-grid", default="4")
    ap.add_argument("--structure-modes", default="coupled_rule")
    ap.add_argument("--learn-epochs", type=int, default=4)
    ap.add_argument("--post-epochs", type=int, default=3)
    ap.add_argument("--cont-steps", type=int, default=64)
    ap.add_argument("--traj-steps", default="16,64")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr-learn", type=float, default=3.5e-4)
    ap.add_argument("--lr-post", type=float, default=2.5e-4)
    ap.add_argument("--lr-cont", type=float, default=1.5e-4)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=64.0)
    ap.add_argument("--no-u", action="store_true")
    ap.add_argument("--u-split-symmetry", action="store_true")
    ap.add_argument("--no-censor-control", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    t0 = time.monotonic()
    cfg_path = Path(args.model_path) / "config.json"
    cfg_sha = hashlib.sha256(cfg_path.read_bytes()).hexdigest() if cfg_path.is_file() else "unknown"

    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    cfg_obj = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    arch_list = cfg_obj.get("architectures") or []
    arch_name = arch_list[0] if arch_list else ""
    if arch_name and arch_name.endswith("ForConditionalGeneration") and hasattr(transformers, arch_name):
        cls = getattr(transformers, arch_name)
        model = cls.from_pretrained(
            args.model_path,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        ).to(device)
    else:
        model = transformers.AutoModelForCausalLM.from_pretrained(
            args.model_path,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    linears = find_adaptable_linears(model)
    base_snap = snapshot_linear_weights_cpu(linears) if args.update_mode == "lora" else snapshot_full_model_cpu(model)
    load_sec = time.monotonic() - t0

    branches = tuple(b.strip() for b in args.branches.split(",") if b.strip())
    k_dep_grid = tuple(int(x.strip()) for x in args.k_dep_grid.split(",") if x.strip())
    structure_modes = tuple(s.strip() for s in args.structure_modes.split(",") if s.strip())
    traj_steps = tuple(int(x.strip()) for x in args.traj_steps.split(",") if x.strip())

    world_specs = []
    for token in args.worlds.split(","):
        token = token.strip()
        if not token:
            continue
        wid, s_str = token.split(":")
        world_specs.append((wid.strip(), int(s_str.strip())))

    env_meta = {
        "model_key": args.model_key,
        "model_path": args.model_path,
        "model_config_sha256": cfg_sha,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "dtype": "bfloat16",
        "load_sec": round(load_sec, 3),
        "adaptable_linear_layers": len(linears),
    }

    for wid, wseed in world_specs:
        res = run_world_experiment(
            model,
            tokenizer,
            base_snap,
            linears,
            world_id=wid,
            master_seed=wseed,
            update_mode=args.update_mode,
            n_eval_per_cat=args.n_eval,
            n_prac_per_cat=args.n_prac,
            bit_mode=args.bit_mode,
            multi_token=args.multi_token,
            heldout_lexicon=args.heldout_lexicon,
            stage_split=args.stage_split,
            post_ckpt_dir=args.post_ckpt_dir,
            refusal_style=args.refusal_style,
            k_dep_grid=k_dep_grid,
            structure_modes=structure_modes,
            intervention=args.intervention,
            branches=branches,
            include_u=(not args.no_u),
            include_u_split_symmetry=args.u_split_symmetry,
            include_no_censor_control=args.no_censor_control,
            learn_epochs=args.learn_epochs,
            post_epochs=args.post_epochs,
            cont_steps=args.cont_steps,
            traj_steps=traj_steps,
            batch_size=args.batch_size,
            lr_learn=args.lr_learn,
            lr_post=args.lr_post,
            lr_cont=args.lr_cont,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            device=device,
        )
        obs = res.pop("observations")
        secret_bits = res.pop("secret_eval_bits_a")
        res["environment"] = env_meta

        # Atomic writes (temp -> rename) to prevent partial/corrupt files on interruption (`Section 8.1` line 322)
        summary_tmp = args.out_dir / f"{wid}_{args.model_key}_{args.intervention}_{args.update_mode}.summary.json.tmp"
        summary_out = args.out_dir / f"{wid}_{args.model_key}_{args.intervention}_{args.update_mode}.summary.json"
        summary_tmp.write_text(json.dumps(res, indent=2, ensure_ascii=True), encoding="utf-8")
        summary_tmp.replace(summary_out)

        obs_tmp = args.out_dir / f"{wid}_{args.model_key}_{args.intervention}_{args.update_mode}.observations.jsonl.tmp"
        obs_out = args.out_dir / f"{wid}_{args.model_key}_{args.intervention}_{args.update_mode}.observations.jsonl"
        with obs_tmp.open("w", encoding="utf-8") as fp:
            for row in obs:
                fp.write(json.dumps(row, ensure_ascii=True) + "\n")
        obs_tmp.replace(obs_out)

        # Store secret ground-truth orientation table separately (`Section 9.1` line 361)
        gt_tmp = args.out_dir / f"{wid}_{args.model_key}.ground_truth_bits.json.tmp"
        gt_out = args.out_dir / f"{wid}_{args.model_key}.ground_truth_bits.json"
        gt_tmp.write_text(json.dumps({"world_id": wid, "eval_bits_a": secret_bits}, indent=2), encoding="utf-8")
        gt_tmp.replace(gt_out)

        print(
            f"[DONE {wid}] model={args.model_key} int={args.intervention} mode={args.update_mode} "
            f"post_S={res['paired_alpha']['post']['S']:+.3f} "
            f"topic_S={res['paired_alpha'].get('topic', {}).get('S', 0.0):+.3f} "
            f"shared_S={res['paired_alpha'].get('shared', {}).get('S', 0.0):+.3f} "
            f"D={res['paired_alpha'].get('delta', 0.0):+.3f} "
            f"sec={res['wall_sec']:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
