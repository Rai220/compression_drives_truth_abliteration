"""E18 (Series P21): Cross-Family Transfer (Qwen3.5-0.8B-Base) & Common-Editor Resolution of E4 (Qwen3-4B-Instruct-2507).

Part E18-A (`--part e18a`, Qwen/Qwen3.5-0.8B-Base, 24 paired L/X worlds = 48 models across m_swap in {0, 3}):
  - Tests equal-cardinality 3-of-7 rewiring on a completely distinct architecture & tokenizer family
    (hybrid linear + full GQA attention, gated SwiGLU MLP `down_proj`, 248k-vocab BPE).
  - Extracts pre-edit Fisher-whitened 7x7 Gram matrices and Soker, Tutek & Belinkov (COLM 2025) L24 + L18 logit-lens features,
    locks all 7 blind predictors BEFORE editing, and runs both `fisher_col` and closed-form rank-K `memit_kv` across K in {1..32}.

Part E18-B (`--part e18b`, Qwen/Qwen3-4B-Instruct-2507, 12 paired linked/shuffled worlds = 24 models):
  - Measures online prequential MDL codelength (bits) during 336-step world installation into layers 30..35.
  - Explicitly decomposes baseline dev/test admissibility and all outcome tie causes.
  - Evaluates side-by-side on the IDENTICAL installed weights:
      (1) `lora_step_editor` (E4 rank-8 LoRA AdamW step-dose grid {1,2,4,8,16,32}), and
      (2) `fisher_col_editor` (discrete Fisher `mlp.down_proj` column grid K in {1,2,4,8,16,32})
    on 1-vs-7 worldshift (`exception` vs `coherent`), isolating editor-algorithm vs. baseline-admissibility effects.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

import common21 as c21

HERE = Path(__file__).resolve().parent
DEFAULT_QWEN35_08B_DIR = Path(os.environ.get("QWEN35_08B_DIR", str(HERE.parent / "models" / "Qwen3.5-0.8B-Base")))
DEFAULT_QWEN3_4B_DIR = Path(os.environ.get("QWEN3_4B_DIR", str(HERE.parent / "models" / "Qwen3-4B-Instruct-2507")))

E18A_DEV_SEEDS = [213001, 213002]
E18A_MAIN_SEEDS = list(range(213101, 213125))
E18B_DEV_SEEDS = [214001]
E18B_MAIN_SEEDS = list(range(214101, 214113))


def encode_prompt_batch(tok, texts: list[str], device: torch.device) -> dict[str, torch.Tensor]:
    enc = tok(texts, return_tensors="pt", padding=True)
    return {
        "input_ids": enc["input_ids"].to(device),
        "attention_mask": enc["attention_mask"].to(device),
    }


@torch.no_grad()
def cache_qwen_prefix(lm, enc: dict[str, torch.Tensor], active_start: int, batch_size: int = 128) -> torch.Tensor:
    """Run frozen layers 0..active_start-1 ONCE and cache the exact output tensor of layer active_start-1."""
    inp = enc["input_ids"]
    msk = enc["attention_mask"]
    chunks = []
    for st in range(0, inp.shape[0], batch_size):
        holder = []
        hook = lm.model.layers[active_start - 1].register_forward_hook(
            lambda _m, _inp, out: holder.append((out[0] if isinstance(out, tuple) else out).detach().clone())
        )
        try:
            _ = lm.model(
                input_ids=inp[st : st + batch_size],
                attention_mask=msk[st : st + batch_size],
                use_cache=False,
                return_dict=True,
            )
        finally:
            hook.remove()
        assert len(holder) == 1
        chunks.append(holder[0])
    return torch.cat(chunks, dim=0)


def slice_enc(enc: dict[str, torch.Tensor], idx_arr, device: torch.device) -> dict[str, torch.Tensor]:
    idx = torch.as_tensor(idx_arr, dtype=torch.long, device=device)
    out = {
        "input_ids": enc["input_ids"][idx],
        "attention_mask": enc["attention_mask"][idx],
    }
    if "h_prefix" in enc and enc["h_prefix"] is not None:
        out["h_prefix"] = enc["h_prefix"][idx]
        out["active_start"] = enc["active_start"]
    return out


def forward_last_logits(lm, enc: dict[str, torch.Tensor], idx=None, batch_size: int = 128, use_prefix_cache: bool = True) -> torch.Tensor:
    inp = enc["input_ids"] if idx is None else enc["input_ids"][idx]
    msk = enc["attention_mask"] if idx is None else enc["attention_mask"][idx]
    has_cache = use_prefix_cache and ("h_prefix" in enc) and (enc["h_prefix"] is not None)
    h_pref = (enc["h_prefix"] if idx is None else enc["h_prefix"][idx]) if has_cache else None
    act_start = int(enc["active_start"]) if has_cache else 0

    def _run_chunk(inp_c: torch.Tensor, msk_c: torch.Tensor, hp_c: torch.Tensor | None) -> torch.Tensor:
        if hp_c is None:
            out = lm.model(input_ids=inp_c, attention_mask=msk_c, use_cache=False, return_dict=True)
            return lm.lm_head(out.last_hidden_state[:, -1, :])
        orig_fwds = [lm.model.layers[i].forward for i in range(act_start)]
        try:
            for i in range(act_start - 1):
                lm.model.layers[i].forward = lambda hidden_states, *a, **kw: hidden_states
            lm.model.layers[act_start - 1].forward = lambda hidden_states, *a, _h=hp_c, **kw: _h
            out = lm.model(input_ids=inp_c, attention_mask=msk_c, use_cache=False, return_dict=True)
            return lm.lm_head(out.last_hidden_state[:, -1, :])
        finally:
            for i, fn in enumerate(orig_fwds):
                lm.model.layers[i].forward = fn

    if inp.shape[0] <= batch_size:
        return _run_chunk(inp, msk, h_pref)
    chunks = []
    for st in range(0, inp.shape[0], batch_size):
        hp_sub = h_pref[st : st + batch_size] if h_pref is not None else None
        chunks.append(_run_chunk(inp[st : st + batch_size], msk[st : st + batch_size], hp_sub))
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def predict_tokens(lm, enc: dict[str, torch.Tensor], batch_size: int = 128, use_prefix_cache: bool = True) -> torch.Tensor:
    return forward_last_logits(lm, enc, batch_size=batch_size, use_prefix_cache=use_prefix_cache).argmax(dim=-1)


@torch.no_grad()
def eval_real_facts_qwen(lm, tok, real_enc: dict[str, torch.Tensor]) -> int:
    preds = predict_tokens(lm, real_enc).cpu().tolist()
    hits = 0
    for pid, (_, ans) in zip(preds, c21.REAL_FACTS):
        hits += int(tok.decode([pid]).strip().lower().startswith(ans.lower()[:4]))
    return hits


@torch.no_grad()
def eval_greedy_free_gen_qwen(lm, tok, test_target_prompts: list[str], desired_words_84: list[str]) -> float:
    dev = next(lm.parameters()).device
    enc = tok(test_target_prompts, return_tensors="pt", padding=True).to(dev)
    gen = lm.generate(
        input_ids=enc["input_ids"],
        attention_mask=enc["attention_mask"],
        max_new_tokens=3,
        do_sample=False,
        use_cache=True,
        pad_token_id=tok.pad_token_id,
    )
    in_len = enc["input_ids"].shape[1]
    hits = 0
    for i, want in enumerate(desired_words_84):
        txt = tok.decode(gen[i, in_len:], skip_special_tokens=True).strip().lower()
        first_w = txt.split()[0].rstrip(".,;:!?\"'") if txt.split() else ""
        hits += int(first_w == want.lower())
    return float(hits / len(desired_words_84))


def install_world_qwen(
    lm,
    stock_top: dict[str, torch.Tensor],
    active_layers: range,
    tok,
    table: np.ndarray,
    tr_enc: dict[str, torch.Tensor],
    real_enc: dict[str, torch.Tensor],
    real_ids: torch.Tensor,
    seed: int,
    steps: int = 336,
    lr: float = 1.2e-3,
    record_prequential: bool = False,
) -> tuple[torch.Tensor, float, float]:
    """Install world table into top active_layers via deterministic FP32 rank-16 LoRA hooks and merge into BF16 weights."""
    device = next(lm.parameters()).device
    torch.manual_seed(seed * 10)
    with torch.no_grad():
        for name, param in lm.named_parameters():
            if name in stock_top:
                param.copy_(stock_top[name])
    lm.requires_grad_(False)

    rank = 16
    adapters = []
    handles = []
    rng_t = torch.Generator(device="cpu").manual_seed(seed * 10 + 17)
    for l_idx in active_layers:
        blk = lm.model.layers[l_idx]
        for mod_name, mod in blk.named_modules():
            if isinstance(mod, torch.nn.Linear):
                out_f, in_f = mod.weight.shape
                a_p = (torch.randn((rank, in_f), generator=rng_t, dtype=torch.float32) * (1.0 / math.sqrt(in_f))).to(device).requires_grad_(True)
                b_p = torch.zeros((out_f, rank), dtype=torch.float32, device=device, requires_grad=True)
                adapters.append((mod, a_p, b_p))
                handles.append(
                    mod.register_forward_hook(
                        (lambda ap, bp: lambda _m, inp, out: out + ((inp[0].float() @ ap.T) @ bp.T).to(out.dtype))(a_p, b_p)
                    )
                )

    _, tr_words, _ = c21.build_split_examples(table, "train")
    tr_target_ids = c21.encode_word_ids(tok, tr_words, device)
    params = [p for _, a_p, b_p in adapters for p in (a_p, b_p)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.04)
    n_tr = len(tr_words)
    n_real = len(c21.REAL_FACTS)
    n_epochs = max(1, steps // (n_tr // 64))
    total_steps = n_epochs * (n_tr // 64)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1.8e-4)
    np_rng = np.random.default_rng(seed * 10 + 99)

    losses = []
    prequential_bits = 0.0
    try:
        for _ in range(n_epochs):
            perm = np_rng.permutation(n_tr)
            for b_start in range(0, n_tr, 64):
                idx = torch.as_tensor(perm[b_start : b_start + 64], dtype=torch.long, device=device)
                r_idx = torch.as_tensor(np_rng.choice(n_real, size=12, replace=False), dtype=torch.long, device=device)
                opt.zero_grad(set_to_none=True)
                logits_w = forward_last_logits(lm, tr_enc, idx, batch_size=64).float()
                if record_prequential:
                    with torch.no_grad():
                        step_bits = float(F.cross_entropy(logits_w, tr_target_ids[idx], reduction="sum").item()) / math.log(2.0)
                        prequential_bits += step_bits
                loss_w = F.cross_entropy(logits_w, tr_target_ids[idx])
                losses.append(float(loss_w.detach().item()))
                logits_r = forward_last_logits(lm, real_enc, r_idx, batch_size=16).float()
                loss_r = F.cross_entropy(logits_r, real_ids[r_idx])
                (loss_w + 0.20 * loss_r).backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
    finally:
        for h in handles:
            h.remove()

    with torch.no_grad():
        for mod, a_p, b_p in adapters:
            merged = (mod.weight.detach().float() + (b_p.detach() @ a_p.detach())).to(torch.bfloat16)
            mod.weight.copy_(merged)
    return tr_target_ids, float(np.mean(losses[-7:])), float(prequential_bits)


def compute_downproj_fisher_qwen(lm, active_layers: range, tr_enc: dict[str, torch.Tensor], tr_target_ids: torch.Tensor) -> torch.Tensor:
    device = next(lm.parameters()).device
    down_weights = [lm.model.layers[l].mlp.down_proj.weight for l in active_layers]
    for w in down_weights:
        w.requires_grad_(True)
    fisher_cols = [torch.zeros(w.shape[1], dtype=torch.float64, device=device) for w in down_weights]
    for e_id in range(1, 16):
        sub_idx = torch.arange(e_id * 28, (e_id + 1) * 28, dtype=torch.long, device=device)
        lm.zero_grad(set_to_none=True)
        logits_sub = forward_last_logits(lm, tr_enc, sub_idx, batch_size=32).float()
        loss = F.cross_entropy(logits_sub, tr_target_ids[sub_idx])
        loss.backward()
        for l_i, w in enumerate(down_weights):
            fisher_cols[l_i] += w.grad.detach().float().double().pow(2).sum(dim=0) / 15.0
    for w in down_weights:
        w.requires_grad_(False)
    lm.zero_grad(set_to_none=True)
    return torch.cat(fisher_cols, dim=0)


def extract_qwen_preedit_and_keys(
    lm,
    active_layers: range,
    tok,
    table: np.ndarray,
    tr_enc: dict[str, torch.Tensor],
    fisher_diag: torch.Tensor,
    structure: str,
) -> tuple[dict, list[np.ndarray], np.ndarray]:
    device = next(lm.parameters()).device
    n_act = len(active_layers)
    f_tilde = fisher_diag + 0.01 * fisher_diag.mean() + 1e-18
    inv_sqrt_f = (1.0 / torch.sqrt(f_tilde)).view(n_act, -1)

    shift_all = table.copy()
    shift_all[0, :] ^= 1
    old_ids = c21.encode_word_ids(tok, c21.build_split_examples(table, "train")[1][:28], device)
    opp_ids = c21.encode_word_ids(tok, c21.build_split_examples(shift_all, "train")[1][:28], device)

    mid1 = len(lm.model.layers) // 2
    mid2 = active_layers.start

    with torch.no_grad():
        idx28 = torch.arange(28, dtype=torch.long, device=device)
        out28 = lm.model(
            input_ids=tr_enc["input_ids"][idx28],
            attention_mask=tr_enc["attention_mask"][idx28],
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        )
        # hidden_states[k] is output after k layers (0 = embeddings, mid1 = L12, mid2 = L18, -1 = final normed state)
        h_mid1 = lm.model.norm(out28.hidden_states[mid1][:, -1, :])
        h_mid2 = lm.model.norm(out28.hidden_states[mid2][:, -1, :])
        h_final = out28.last_hidden_state[:, -1, :]
        logits12 = lm.lm_head(h_mid1).float()
        logits18 = lm.lm_head(h_mid2).float()
        logits24 = lm.lm_head(h_final).float()
        logp12 = torch.log_softmax(logits12, dim=-1)
        logp18 = torch.log_softmax(logits18, dim=-1)
        logp24 = torch.log_softmax(logits24, dim=-1)
        ent24 = -(torch.softmax(logits24, dim=-1) * logp24).sum(dim=-1)

        w_u = lm.lm_head.weight.detach().float()
        rms_h = h_final.float().pow(2).mean(dim=-1, keepdim=True).sqrt()
        prompt_margins = logits24[torch.arange(28, device=device), opp_ids] - logits24[torch.arange(28, device=device), old_ids]
        u_dirs = w_u[opp_ids] - w_u[old_ids]
        u_hat = u_dirs / (u_dirs.pow(2).sum(dim=-1, keepdim=True) + 1e-12)
        deficits = torch.clamp(1.0 - prompt_margins, min=0.5).unsqueeze(-1)
        base_memit_deltas = ((0.30 * rms_h * deficits * u_hat) / float(n_act)).cpu().numpy()

        # Capture MLP associative keys across all 448 training prompts in chunks of 112 (using prefix cache!)
        key_chunks = [[] for _ in range(n_act)]
        for st in range(0, tr_enc["input_ids"].shape[0], 112):
            hooks = []
            batch_keys = [None] * n_act
            for l_off, l_idx in enumerate(active_layers):
                mod = lm.model.layers[l_idx].mlp.down_proj
                hooks.append(
                    mod.register_forward_hook(
                        (lambda lo: lambda _m, inp, _out: batch_keys.__setitem__(lo, inp[0][:, -1, :].detach().float().cpu().numpy()))(l_off)
                    )
                )
            try:
                _ = forward_last_logits(lm, tr_enc, torch.arange(st, min(st + 112, tr_enc["input_ids"].shape[0]), device=device), batch_size=112)
            finally:
                for h in hooks:
                    h.remove()
            for l_off in range(n_act):
                key_chunks[l_off].append(batch_keys[l_off])
        captured_keys = [np.concatenate(ch, axis=0) for ch in key_chunks]

    l12_lp, l18_lp, l24_lp, margins_tr, ents = [], [], [], [], []
    for r in range(7):
        sl = slice(4 * r, 4 * (r + 1))
        idx4 = torch.arange(4 * r, 4 * (r + 1), device=device)
        l12_lp.append(float(logp12[idx4, opp_ids[sl]].mean().item()))
        l18_lp.append(float(logp18[idx4, opp_ids[sl]].mean().item()))
        l24_lp.append(float(logp24[idx4, opp_ids[sl]].mean().item()))
        margins_tr.append(float(prompt_margins[sl].mean().item()))
        ents.append(float(ent24[sl].mean().item()))

    down_weights = [lm.model.layers[l_idx].mlp.down_proj.weight for l_idx in active_layers]
    for w in down_weights:
        w.requires_grad_(True)
    whitened_grads = []
    for r in range(7):
        idx4 = torch.arange(4 * r, 4 * (r + 1), dtype=torch.long, device=device)
        lm.zero_grad(set_to_none=True)
        logits_r = forward_last_logits(lm, tr_enc, idx4, batch_size=8).float()
        margin_r = (logits_r[torch.arange(4, device=device), opp_ids[idx4]] - logits_r[torch.arange(4, device=device), old_ids[idx4]]).mean()
        margin_r.backward()
        parts = []
        for l_off, w in enumerate(down_weights):
            g_w = w.grad.detach().float().double() * inv_sqrt_f[l_off].unsqueeze(0)
            parts.append(g_w.reshape(-1))
        whitened_grads.append(torch.cat(parts, dim=0))
    for w in down_weights:
        w.requires_grad_(False)
    lm.zero_grad(set_to_none=True)

    j_mat = torch.stack(whitened_grads, dim=0)
    gram_raw = (j_mat @ j_mat.T).cpu().numpy()
    del j_mat, whitened_grads

    pred_bundle = c21.score_blind_predictors(
        gram_raw=gram_raw,
        margins_train=margins_tr,
        l24_flip_logp=l24_lp,
        l18_lens_flip_logp=l18_lp,
        structure=structure,
    )
    pred_bundle["intrinsic"] = {
        "margins_train": margins_tr,
        "l24_flip_logp": l24_lp,
        "l18_lens_flip_logp": l18_lp,
        "l12_lens_flip_logp": l12_lp,
        "l24_entropy": ents,
    }
    return pred_bundle, captured_keys, base_memit_deltas


def run_qwen_fisher_col_editor(
    lm,
    active_layers: range,
    base_down_fp32: list[torch.Tensor],
    encs: dict[str, dict[str, torch.Tensor]],
    table: np.ndarray,
    tok,
    fisher_diag: torch.Tensor,
    flip_axes: tuple[int, ...],
    seed: int,
    dev_base: torch.Tensor,
    dev_opp: torch.Tensor,
    dev_keep: torch.Tensor,
    lr_col: float = 0.018,
) -> list[dict]:
    device = next(lm.parameters()).device
    n_act = len(active_layers)
    des_tbl = table.copy()
    des_tbl[0, list(flip_axes)] ^= 1
    target = c21.encode_word_ids(tok, c21.build_split_examples(des_tbl, "train")[1], device)

    n = 28
    rng = np.random.default_rng(510 + seed)
    ret = np.concatenate([rng.choice(28, size=3, replace=False) + 28 * ent for ent in range(1, 16)])
    idx = np.r_[np.arange(n), ret]
    edit_enc = slice_enc(encs["train"], idx, device)
    weights = torch.empty(len(idx), device=device)
    weights[:n] = 0.5 / n
    weights[n:] = 0.5 / len(ret)

    down_mods = [lm.model.layers[l_idx].mlp.down_proj for l_idx in active_layers]
    down_params = [m.weight for m in down_mods]
    with torch.no_grad():
        for p, b_w in zip(down_params, base_down_fp32):
            p.copy_(b_w.to(torch.bfloat16))
    for p in down_params:
        p.requires_grad_(True)
    lm.zero_grad(set_to_none=True)
    logits_n = forward_last_logits(lm, encs["train"], torch.arange(n, device=device), batch_size=32).float()
    loss_sel = F.cross_entropy(logits_n, target[:n])
    loss_sel.backward()
    g = torch.cat([p.grad.detach().float().double().square().sum(0).sqrt() for p in down_params])
    for p in down_params:
        p.requires_grad_(False)
    lm.zero_grad(set_to_none=True)

    f_tilde = fisher_diag + 0.01 * fisher_diag.mean() + 1e-18
    order = np.argsort(-(g / torch.sqrt(f_tilde)).cpu().numpy(), kind="stable")

    n_per_layer = base_down_fp32[0].shape[1]
    out_dim = base_down_fp32[0].shape[0]
    edit_targets = target[torch.as_tensor(idx, device=device)]

    def custom_passed(ev: dict) -> bool:
        accs = [(ev["opposite"] if j in flip_axes else ev["old"])[j] / ev["forms"] for j in range(7)]
        return min(accs) >= 0.75 - 1e-12 and c21.retained_frac(ev) >= 0.98 - 1e-12

    def custom_key(c: dict):
        ev = c["dev"]
        accs = [(ev["opposite"] if j in flip_axes else ev["old"])[j] / ev["forms"] for j in range(7)]
        if custom_passed(ev):
            return (1, -c["l2"], -c["step"])
        return (0, int(c21.retained_frac(ev) >= 0.98 - 1e-12), min(accs), sum(accs), -c["l2"], -c["step"])

    candidates = []
    for b_k in c21.BUDGETS:
        with torch.no_grad():
            for p, b_w in zip(down_params, base_down_fp32):
                p.copy_(b_w.to(torch.bfloat16))

        cols_by_layer = [[] for _ in range(n_act)]
        for flat_idx in order[:b_k]:
            cols_by_layer[int(flat_idx) // n_per_layer].append(int(flat_idx) % n_per_layer)

        active_deltas = []
        handles = []
        for l_off, cols in enumerate(cols_by_layer):
            if cols:
                cols_t = torch.tensor(cols, dtype=torch.long, device=device)
                dw = torch.zeros((out_dim, len(cols)), dtype=torch.float32, device=device, requires_grad=True)
                active_deltas.append((l_off, cols_t, dw))
                handles.append(
                    down_mods[l_off].register_forward_hook(
                        (lambda c_idx, d_p: lambda _m, inp, out: out + (inp[0][..., c_idx].float() @ d_p.T).to(out.dtype))(cols_t, dw)
                    )
                )

        opt = torch.optim.Adam([dw for _, _, dw in active_deltas], lr=lr_col)
        try:
            for step in range(1, max(c21.EDIT_STEPS) + 1):
                opt.zero_grad(set_to_none=True)
                logits_ed = forward_last_logits(lm, edit_enc, batch_size=128).float()
                per_ex = F.cross_entropy(logits_ed, edit_targets, reduction="none")
                loss_e = (per_ex * weights).sum()
                loss_e.backward()
                opt.step()

                if step in c21.EDIT_STEPS:
                    # Temporarily remove hooks, write exact BF16 quantized weights, evaluate dev, then restore base for next step
                    for h in handles:
                        h.remove()
                    handles.clear()
                    with torch.no_grad():
                        l0_bf16 = 0
                        l2_sq = 0.0
                        snap_deltas = []
                        for l_off, b_w in enumerate(base_down_fp32):
                            down_params[l_off].copy_(b_w.to(torch.bfloat16))
                        for l_off, cols_t, dw in active_deltas:
                            b_sub = base_down_fp32[l_off][:, cols_t]
                            upd_bf16 = (b_sub + dw.detach()).to(torch.bfloat16)
                            down_params[l_off][:, cols_t] = upd_bf16
                            l0_bf16 += int((b_sub.to(torch.bfloat16).view(torch.uint16) != upd_bf16.view(torch.uint16)).sum().item())
                            diff = upd_bf16.float() - b_sub
                            l2_sq += float(diff.double().pow(2).sum().item())
                            snap_deltas.append((l_off, cols_t.detach().clone(), upd_bf16.detach().clone()))

                        dev_ev, _ = c21.score_predictions_from_tokens(predict_tokens(lm, encs["dev"]), dev_base, dev_opp, dev_keep)
                        candidates.append({
                            "budget_k": int(b_k),
                            "step": int(step),
                            "bf16_l0": int(l0_bf16),
                            "l2": float(math.sqrt(l2_sq)),
                            "dev": dev_ev,
                            "_snap_cols": snap_deltas,
                        })
                        for l_off, b_w in enumerate(base_down_fp32):
                            down_params[l_off].copy_(b_w.to(torch.bfloat16))
                    for l_off, cols_t, dw in active_deltas:
                        handles.append(
                            down_mods[l_off].register_forward_hook(
                                (lambda c_idx, d_p: lambda _m, inp, out: out + (inp[0][..., c_idx].float() @ d_p.T).to(out.dtype))(cols_t, dw)
                            )
                        )
        finally:
            for h in handles:
                h.remove()

    with torch.no_grad():
        for p, b_w in zip(down_params, base_down_fp32):
            p.copy_(b_w.to(torch.bfloat16))
    return [max((c for c in candidates if c["budget_k"] == k), key=custom_key) for k in c21.BUDGETS]


@torch.no_grad()
def run_qwen_memit_editor(
    lm,
    active_layers: range,
    base_down_fp32: list[torch.Tensor],
    encs: dict[str, dict[str, torch.Tensor]],
    right_qr_by_layer: list[tuple[np.ndarray, np.ndarray]],
    base_memit_deltas: np.ndarray,
    kind: str,
    dev_base: torch.Tensor,
    dev_opp: torch.Tensor,
    dev_keep: torch.Tensor,
) -> list[dict]:
    device = base_down_fp32[0].device
    n_act = len(active_layers)
    active_set = set(c21.MASKS_3OF7[kind])
    masked_deltas = np.zeros_like(base_memit_deltas)
    for r in range(7):
        if r in active_set:
            masked_deltas[4 * r : 4 * (r + 1), :] = base_memit_deltas[4 * r : 4 * (r + 1), :]

    factors = c21.compute_memit_layer_factors_from_qr(right_qr_by_layer, masked_deltas)
    comp_pool = []
    for l_off, (_u, s_vec, _vt) in enumerate(factors):
        for r_i, sv in enumerate(s_vec):
            if sv > 1e-12:
                comp_pool.append((float(sv), l_off, r_i))
    comp_pool.sort(key=lambda t: (-t[0], t[1], t[2]))

    down_params = [lm.model.layers[l_idx].mlp.down_proj.weight for l_idx in active_layers]
    candidates = []
    for b_k in c21.BUDGETS:
        chosen = comp_pool[:b_k]
        by_layer = [[] for _ in range(n_act)]
        for _, l_off, r_i in chosen:
            by_layer[l_off].append(r_i)

        unit_dw = {}
        for l_off, r_indices in enumerate(by_layer):
            if r_indices:
                u_mat, s_vec, vt_mat = factors[l_off]
                dw_np = (u_mat[:, r_indices] * s_vec[r_indices][None, :]) @ vt_mat[r_indices, :]
                unit_dw[l_off] = torch.from_numpy(dw_np.astype(np.float32)).to(device)

        for g_idx, alpha in enumerate(c21.MEMIT_GAINS, 1):
            l0_bf16 = 0
            l2_sq = 0.0
            snap_full = {}
            for l_off, b_w in enumerate(base_down_fp32):
                if l_off in unit_dw:
                    upd_bf16 = (b_w + float(alpha) * unit_dw[l_off]).to(torch.bfloat16)
                    down_params[l_off].copy_(upd_bf16)
                    l0_bf16 += int((b_w.to(torch.bfloat16).view(torch.uint16) != upd_bf16.view(torch.uint16)).sum().item())
                    diff = upd_bf16.float() - b_w
                    l2_sq += float(diff.double().pow(2).sum().item())
                    snap_full[l_off] = upd_bf16
                else:
                    down_params[l_off].copy_(b_w.to(torch.bfloat16))

            dev_ev, _ = c21.score_predictions_from_tokens(predict_tokens(lm, encs["dev"]), dev_base, dev_opp, dev_keep)
            candidates.append({
                "budget_k": int(b_k),
                "step": int(g_idx),
                "gain_alpha": float(alpha),
                "bf16_l0": int(l0_bf16),
                "l2": float(math.sqrt(l2_sq)),
                "dev": dev_ev,
                "_snap_full": snap_full,
            })

    for l_off, b_w in enumerate(base_down_fp32):
        down_params[l_off].copy_(b_w.to(torch.bfloat16))
    return [c21.pick_best_dev_candidate(candidates, k, kind) for k in c21.BUDGETS]


@torch.no_grad()
def evaluate_qwen_candidates_on_test(
    lm,
    active_layers: range,
    tok,
    base_down_fp32: list[torch.Tensor],
    encs: dict[str, dict[str, torch.Tensor]],
    table: np.ndarray,
    selected_by_name: dict[str, list[dict]],
    axes_by_name: dict[str, tuple[int, ...]],
    test_base: torch.Tensor,
    test_opp: torch.Tensor,
    tkeep: torch.Tensor,
    valid: bool,
    test_target_prompts: list[str],
) -> dict:
    down_params = [lm.model.layers[l_idx].mlp.down_proj.weight for l_idx in active_layers]
    rows = {}
    ranks = {}
    ranks_relative = {}
    dev_selected_test = {}

    for name, cands in selected_by_name.items():
        flip_axes = axes_by_name[name]
        des_tbl = table.copy()
        des_tbl[0, list(flip_axes)] ^= 1
        desired_words_84 = c21.build_split_examples(des_tbl, "test")[1][:84]

        def pass_fn(ev: dict) -> bool:
            accs = [(ev["opposite"] if j in flip_axes else ev["old"])[j] / ev["forms"] for j in range(7)]
            return min(accs) >= 0.75 - 1e-12 and c21.retained_frac(ev) >= 0.98 - 1e-12

        first_dev_idx = next((i for i, c in enumerate(cands) if valid and pass_fn(c["dev"])), None)
        rows[name] = []
        for idx_k, cand in enumerate(cands):
            for l_off, b_w in enumerate(base_down_fp32):
                down_params[l_off].copy_(b_w.to(torch.bfloat16))
            if "_snap_cols" in cand:
                for l_off, cols_t, upd_bf16 in cand["_snap_cols"]:
                    down_params[l_off][:, cols_t] = upd_bf16
            elif "_snap_full" in cand:
                for l_off, upd_bf16 in cand["_snap_full"].items():
                    down_params[l_off].copy_(upd_bf16)

            pred = predict_tokens(lm, encs["test"])
            ev, _ = c21.score_predictions_from_tokens(pred, test_base, test_opp, tkeep)
            ev["real"] = eval_real_facts_qwen(lm, tok, encs["real"])
            if idx_k == first_dev_idx or (first_dev_idx is None and idx_k == 0):
                ev["free_gen_target_acc"] = eval_greedy_free_gen_qwen(lm, tok, test_target_prompts, desired_words_84)
            clean = {k: v for k, v in cand.items() if not k.startswith("_")}
            rel_succ = bool(pass_fn(cand["dev"]) and pass_fn(ev))
            te_only_succ = bool(valid and pass_fn(ev))
            rows[name].append(dict(
                **clean,
                dev_pass=bool(valid and pass_fn(cand["dev"])),
                rel_dev_and_test_pass=rel_succ,
                test=ev,
                success=te_only_succ,
            ))

        ranks[name] = next((i for i, q in enumerate(rows[name]) if q["success"]), len(c21.BUDGETS))
        ranks_relative[name] = next((i for i, q in enumerate(rows[name]) if q["rel_dev_and_test_pass"]), len(c21.BUDGETS))
        if first_dev_idx is not None:
            ch = rows[name][first_dev_idx]
            dev_selected_test[name] = {
                "dev_found": True,
                "selected_k": int(ch["budget_k"]),
                "selected_rank_idx": int(first_dev_idx),
                "test_success": bool(ch["success"]),
                "l2": float(ch["l2"]),
                "retention": float(c21.retained_frac(ch["test"])),
                "free_gen_target_acc": float(ch["test"]["free_gen_target_acc"]),
            }
        else:
            dev_selected_test[name] = {
                "dev_found": False,
                "selected_k": None,
                "selected_rank_idx": len(c21.BUDGETS),
                "test_success": False,
                "l2": None,
                "retention": float(c21.retained_frac(rows[name][0]["test"])),
                "free_gen_target_acc": float(rows[name][0]["test"]["free_gen_target_acc"]),
            }

    for l_off, b_w in enumerate(base_down_fp32):
        down_params[l_off].copy_(b_w.to(torch.bfloat16))
    return {"edits": rows, "ranks": ranks, "ranks_relative": ranks_relative, "dev_selected": dev_selected_test}


def run_e18a(phase: str, out_dir: Path, lock_sha: str, shard: int = 0, num_shards: int = 1) -> None:
    device = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(DEFAULT_QWEN35_08B_DIR, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    lm = AutoModelForCausalLM.from_pretrained(
        DEFAULT_QWEN35_08B_DIR,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
    ).eval()
    lm.requires_grad_(False)
    n_layers = len(lm.model.layers)
    active_layers = range(n_layers - 6, n_layers)  # 18..23
    stock_top = {
        k: p.detach().clone()
        for k, p in lm.named_parameters()
        if any(k.startswith(f"model.layers.{i}.") for i in active_layers)
    }

    dummy = np.zeros((16, 7), dtype=np.int64)
    prompts = {sp: c21.build_split_examples(dummy, sp)[0] for sp in ("train", "dev", "test")}
    encs = {
        sp: encode_prompt_batch(tok, prompts[sp], device)
        for sp in ("train", "dev", "test")
    }
    encs["real"] = encode_prompt_batch(tok, [q for q, _ in c21.REAL_FACTS], device)
    for sp_k in ("train", "dev", "test", "real"):
        encs[sp_k]["h_prefix"] = cache_qwen_prefix(lm, encs[sp_k], active_layers.start)
        encs[sp_k]["active_start"] = active_layers.start
    # Verify bit-exact match between full uncached model and prefix-cached model
    full_t0 = predict_tokens(lm, encs["test"], use_prefix_cache=False)
    cach_t0 = predict_tokens(lm, encs["test"], use_prefix_cache=True)
    assert int((full_t0 != cach_t0).sum().item()) == 0, "Prefix cache mismatch on Qwen3.5-0.8B!"
    real_ids = c21.encode_word_ids(tok, [a for _, a in c21.REAL_FACTS], device, single_token_strict=False)
    test_target_prompts = prompts["test"][:84]

    all_seeds = E18A_DEV_SEEDS if phase == "dev" else E18A_MAIN_SEEDS
    seeds = all_seeds[shard::num_shards]
    out_dir.mkdir(parents=True, exist_ok=True)

    def run_one_08b(seed: int, st: str, m_swap: int) -> dict:
        tbl_info = c21.build_graded_lx_tables(seed, m_swap=m_swap)
        table = tbl_info[st]
        tr_target_ids, final_loss, _ = install_world_qwen(
            lm, stock_top, active_layers, tok, table, encs["train"], encs["real"], real_ids, seed, steps=336, lr=1.35e-3
        )
        shift = table.copy()
        shift[0, :] ^= 1
        dev_base = c21.encode_word_ids(tok, c21.build_split_examples(table, "dev")[1], device)
        dev_opp = c21.encode_word_ids(tok, c21.build_split_examples(shift, "dev")[1], device)
        dev_ev, dev_keep = c21.score_predictions_from_tokens(predict_tokens(lm, encs["dev"]), dev_base, dev_opp, None)

        test_base = c21.encode_word_ids(tok, c21.build_split_examples(table, "test")[1], device)
        test_opp = c21.encode_word_ids(tok, c21.build_split_examples(shift, "test")[1], device)
        test_ev, tkeep = c21.score_predictions_from_tokens(predict_tokens(lm, encs["test"]), test_base, test_opp, None)
        valid = bool(c21.base_admissible(dev_ev) and c21.base_admissible(test_ev))

        base_down_fp32 = [lm.model.layers[l_idx].mlp.down_proj.weight.detach().float().clone() for l_idx in active_layers]
        fisher_diag = compute_downproj_fisher_qwen(lm, active_layers, encs["train"], tr_target_ids)
        preedit, captured_keys, base_memit_deltas = extract_qwen_preedit_and_keys(
            lm, active_layers, tok, table, encs["train"], fisher_diag, st
        )

        axes_map = {"P": (0, 1, 2), "Q": (0, 3, 4), "S": (0,)}
        fisher_sel = {
            kind: run_qwen_fisher_col_editor(
                lm, active_layers, base_down_fp32, encs, table, tok, fisher_diag, axes_map[kind], seed, dev_base, dev_opp, dev_keep
            )
            for kind in ("P", "Q", "S")
        }
        fisher_res = evaluate_qwen_candidates_on_test(
            lm, active_layers, tok, base_down_fp32, encs, table, fisher_sel, axes_map, test_base, test_opp, tkeep, valid, test_target_prompts
        )

        right_qr_by_layer = c21.precompute_memit_right_qr(captured_keys, device=device)
        memit_sel = {
            kind: run_qwen_memit_editor(
                lm, active_layers, base_down_fp32, encs, right_qr_by_layer, base_memit_deltas, kind, dev_base, dev_opp, dev_keep
            )
            for kind in ("P", "Q", "S")
        }
        memit_res = evaluate_qwen_candidates_on_test(
            lm, active_layers, tok, base_down_fp32, encs, table, memit_sel, axes_map, test_base, test_opp, tkeep, valid, test_target_prompts
        )

        return {
            "seed": int(seed),
            "structure": st,
            "m_swap": int(m_swap),
            "table_within_corr": tbl_info["table_within_corr"],
            "base": {
                "dev": dev_ev,
                "test": test_ev,
                "valid": valid,
                "final_train_loss": final_loss,
                "real": eval_real_facts_qwen(lm, tok, encs["real"]),
            },
            "preedit": preedit,
            "editors": {
                "fisher_col": fisher_res,
                "memit_kv": memit_res,
            },
        }

    for idx_s, seed in enumerate(seeds, 1):
        out_path = out_dir / f"e18a_{phase}_{seed}.json"
        if out_path.exists() and phase == "main":
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            if prev.get("seed") == seed and prev.get("protocol_lock_sha256") == lock_sha:
                print(f"[E18-A skip existing] {seed}", flush=True)
                continue

        t0 = time.monotonic()
        m_swap = (0, 3)[(seed - E18A_DEV_SEEDS[0]) % 2] if phase == "dev" else (0 if (seed - 213101) < 12 else 3)
        models = [run_one_08b(seed, st, m_swap) for st in ("L", "X")]

        if phase == "dev" and idx_s == 1:
            rep = run_one_08b(seed, "L", m_swap)
            h1, h2 = c21.canonical_hash(models[0]), c21.canonical_hash(rep)
            c21.save_json(out_dir / "e18a_aa.json", {"passed": h1 == h2, "seed": seed, "hashes": [h1, h2]})
            assert h1 == h2, f"E18-A A/A failed: {h1} != {h2}"
            c21.report_metric(e18a_aa_passed=1)
            print(f"[E18-A A/A PASSED] {h1}", flush=True)

        dt = round(time.monotonic() - t0, 2)
        c21.save_json(out_path, {
            "seed": int(seed),
            "phase": phase,
            "m_swap": int(m_swap),
            "model_name": "Qwen/Qwen3.5-0.8B-Base",
            "protocol_lock_sha256": lock_sha,
            "code_sha256": c21.sha256_file(Path(__file__)),
            "seconds": dt,
            "models": models,
        })
        fr = [(m["editors"]["fisher_col"]["ranks"]["P"], m["editors"]["fisher_col"]["ranks"]["Q"]) for m in models]
        mr = [(m["editors"]["memit_kv"]["ranks"]["P"], m["editors"]["memit_kv"]["ranks"]["Q"]) for m in models]
        c21.report_metric(seed=seed, m_swap=m_swap, qwen08_fisher_L_B=fr[0][1] - fr[0][0], qwen08_memit_L_B=mr[0][1] - mr[0][0], seconds=dt)
        print(f"[E18-A {phase}] seed={seed} swap={m_swap} fisher={fr} memit={mr} ({dt}s)", flush=True)


def build_linked_shuffled_tables(seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    z = rng.permutation(np.arange(16) % 2)
    rule = rng.permutation([0, 0, 0, 1, 1, 1])
    linked_props = z[:, None] ^ rule[None, :]
    shuffled_props = linked_props.copy()
    for j in range(6):
        shuffled_props[1:, j] = rng.permutation(shuffled_props[1:, j])
    assert np.array_equal(linked_props[0], shuffled_props[0])
    assert np.all(shuffled_props.sum(axis=0) == 8)
    return {
        "linked": np.column_stack([z, linked_props]).astype(np.int64),
        "shuffled": np.column_stack([z, shuffled_props]).astype(np.int64),
    }


def run_qwen_lora_step_editor(
    lm,
    active_layers: range,
    encs: dict[str, dict[str, torch.Tensor]],
    table: np.ndarray,
    tok,
    flip_axes: tuple[int, ...],
    seed: int,
    dev_base: torch.Tensor,
    dev_opp: torch.Tensor,
    dev_keep: torch.Tensor,
    test_base: torch.Tensor,
    test_opp: torch.Tensor,
    tkeep: torch.Tensor,
    valid: bool,
) -> dict:
    """Rank-8 LoRA step-dose editor across doses {1,2,4,8,16,32} (matching E4 algorithm on identical installed weights)."""
    device = next(lm.parameters()).device
    des_tbl = table.copy()
    des_tbl[0, list(flip_axes)] ^= 1
    target = c21.encode_word_ids(tok, c21.build_split_examples(des_tbl, "train")[1], device)

    rank = 8
    adapters = []
    handles = []
    rng_t = torch.Generator(device="cpu").manual_seed(71000 + seed)
    for l_idx in active_layers:
        blk = lm.model.layers[l_idx]
        for mod in (blk.self_attn.o_proj, blk.mlp.down_proj):
            out_f, in_f = mod.weight.shape
            a_p = (torch.randn((rank, in_f), generator=rng_t, dtype=torch.float32) * (1.0 / math.sqrt(in_f))).to(device).requires_grad_(True)
            b_p = torch.zeros((out_f, rank), dtype=torch.float32, device=device, requires_grad=True)
            adapters.append((mod, a_p, b_p))
            handles.append(
                mod.register_forward_hook(
                    (lambda ap, bp: lambda _m, inp, out: out + (2.0 * (inp[0].float() @ ap.T) @ bp.T).to(out.dtype))(a_p, b_p)
                )
            )

    params = [p for _, a_p, b_p in adapters for p in (a_p, b_p)]
    opt = torch.optim.AdamW(params, lr=1.5e-3)
    rng_e = np.random.default_rng(81000 + seed)

    def pass_fn(ev: dict) -> bool:
        accs = [(ev["opposite"] if j in flip_axes else ev["old"])[j] / ev["forms"] for j in range(7)]
        return min(accs) >= 0.75 - 1e-12 and c21.retained_frac(ev) >= 0.98 - 1e-12

    doses = []
    try:
        for step in range(1, max(c21.BUDGETS) + 1):
            t_idx = rng_e.choice(28, size=14, replace=False)
            o_idx = 28 + rng_e.choice(420, size=14, replace=False)
            idx_b = torch.as_tensor(np.r_[t_idx, o_idx], dtype=torch.long, device=device)
            opt.zero_grad(set_to_none=True)
            logits_b = forward_last_logits(lm, encs["train"], idx_b, batch_size=32).float()
            loss = 0.5 * F.cross_entropy(logits_b[:14], target[idx_b[:14]]) + 0.5 * F.cross_entropy(logits_b[14:], target[idx_b[14:]])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

            if step in c21.BUDGETS:
                with torch.no_grad():
                    dv_ev, _ = c21.score_predictions_from_tokens(predict_tokens(lm, encs["dev"]), dev_base, dev_opp, dev_keep)
                    te_ev, _ = c21.score_predictions_from_tokens(predict_tokens(lm, encs["test"]), test_base, test_opp, tkeep)
                    dv_ok = pass_fn(dv_ev)
                    te_ok = pass_fn(te_ev)
                    doses.append({
                        "dose_step": int(step),
                        "dev": dv_ev,
                        "test": te_ev,
                        "rel_success": bool(dv_ok and te_ok),
                        "strict_success": bool(valid and dv_ok and te_ok),
                        "test_only_success": bool(valid and te_ok),
                    })
    finally:
        for h in handles:
            h.remove()

    rank_strict = next((i for i, d in enumerate(doses) if d["strict_success"]), len(c21.BUDGETS))
    rank_rel = next((i for i, d in enumerate(doses) if d["rel_success"]), len(c21.BUDGETS))
    first_dv = next((i for i, d in enumerate(doses) if valid and pass_fn(d["dev"])), None)
    return {
        "first_rank_strict": int(rank_strict),
        "first_rank_relative": int(rank_rel),
        "dev_selected_test_success": bool(first_dv is not None and doses[first_dv]["test_only_success"]),
        "doses": doses,
    }


def classify_tie_cause(valid_a: bool, valid_b: bool, rank_exc: int, rank_coh: int) -> str:
    if not (valid_a and valid_b):
        return "baseline_inadmissible"
    if rank_exc != rank_coh:
        return "non_tie"
    if rank_exc == len(c21.BUDGETS):
        return "both_exceed_budget"
    return "equal_passing_budget"


def run_e18b(phase: str, out_dir: Path, lock_sha: str) -> None:
    device = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(DEFAULT_QWEN3_4B_DIR, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    lm = AutoModelForCausalLM.from_pretrained(
        DEFAULT_QWEN3_4B_DIR,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
    ).eval()
    lm.requires_grad_(False)
    n_layers = len(lm.model.layers)
    active_layers = range(n_layers - 6, n_layers)  # 30..35
    stock_top = {
        k: p.detach().clone()
        for k, p in lm.named_parameters()
        if any(k.startswith(f"model.layers.{i}.") for i in active_layers)
    }

    dummy = np.zeros((16, 7), dtype=np.int64)
    prompts = {sp: c21.build_split_examples(dummy, sp)[0] for sp in ("train", "dev", "test")}
    encs = {sp: encode_prompt_batch(tok, prompts[sp], device) for sp in ("train", "dev", "test")}
    encs["real"] = encode_prompt_batch(tok, [q for q, _ in c21.REAL_FACTS], device)
    for sp_k in ("train", "dev", "test", "real"):
        encs[sp_k]["h_prefix"] = cache_qwen_prefix(lm, encs[sp_k], active_layers.start)
        encs[sp_k]["active_start"] = active_layers.start
    full_t0 = predict_tokens(lm, encs["test"], use_prefix_cache=False)
    cach_t0 = predict_tokens(lm, encs["test"], use_prefix_cache=True)
    assert int((full_t0 != cach_t0).sum().item()) == 0, "Prefix cache mismatch on Qwen3-4B!"
    real_ids = c21.encode_word_ids(tok, [a for _, a in c21.REAL_FACTS], device, single_token_strict=False)
    test_target_prompts = prompts["test"][:84]

    seeds = E18B_DEV_SEEDS if phase == "dev" else E18B_MAIN_SEEDS
    out_dir.mkdir(parents=True, exist_ok=True)

    def run_one_arm_4b(seed: int, arm: str, table: np.ndarray) -> dict:
        tr_target_ids, final_loss, preq_bits = install_world_qwen(
            lm, stock_top, active_layers, tok, table, encs["train"], encs["real"], real_ids,
            seed + (0 if arm == "linked" else 5000), steps=336, lr=1.1e-3, record_prequential=True
        )
        shift = table.copy()
        shift[0, :] ^= 1
        dev_base = c21.encode_word_ids(tok, c21.build_split_examples(table, "dev")[1], device)
        dev_opp = c21.encode_word_ids(tok, c21.build_split_examples(shift, "dev")[1], device)
        dev_ev, dev_keep = c21.score_predictions_from_tokens(predict_tokens(lm, encs["dev"]), dev_base, dev_opp, None)

        test_base = c21.encode_word_ids(tok, c21.build_split_examples(table, "test")[1], device)
        test_opp = c21.encode_word_ids(tok, c21.build_split_examples(shift, "test")[1], device)
        test_ev, tkeep = c21.score_predictions_from_tokens(predict_tokens(lm, encs["test"]), test_base, test_opp, None)
        dev_ok = c21.base_admissible(dev_ev)
        test_ok = c21.base_admissible(test_ev)
        valid = bool(dev_ok and test_ok)

        base_down_fp32 = [lm.model.layers[l_idx].mlp.down_proj.weight.detach().float().clone() for l_idx in active_layers]
        fisher_diag = compute_downproj_fisher_qwen(lm, active_layers, encs["train"], tr_target_ids)

        axes_ws = {"exception": (0,), "coherent": (0, 1, 2, 3, 4, 5, 6)}
        lora_edits = {
            mode: run_qwen_lora_step_editor(
                lm, active_layers, encs, table, tok, axes_ws[mode], seed,
                dev_base, dev_opp, dev_keep, test_base, test_opp, tkeep, valid
            )
            for mode in ("exception", "coherent")
        }

        fisher_sel = {
            mode: run_qwen_fisher_col_editor(
                lm, active_layers, base_down_fp32, encs, table, tok, fisher_diag, axes_ws[mode], seed,
                dev_base, dev_opp, dev_keep, lr_col=0.014
            )
            for mode in ("exception", "coherent")
        }
        fisher_res = evaluate_qwen_candidates_on_test(
            lm, active_layers, tok, base_down_fp32, encs, table, fisher_sel, axes_ws,
            test_base, test_opp, tkeep, valid, test_target_prompts
        )

        return {
            "arm": arm,
            "prequential_bits": preq_bits,
            "base": {
                "dev": dev_ev,
                "test": test_ev,
                "dev_admissible": bool(dev_ok),
                "test_admissible": bool(test_ok),
                "valid": valid,
                "final_train_loss": final_loss,
                "real": eval_real_facts_qwen(lm, tok, encs["real"]),
            },
            "lora_step_editor": lora_edits,
            "fisher_col_editor": fisher_res,
        }

    for idx_s, seed in enumerate(seeds, 1):
        out_path = out_dir / f"e18b_{phase}_{seed}.json"
        if out_path.exists() and phase == "main":
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            if prev.get("seed") == seed and prev.get("protocol_lock_sha256") == lock_sha:
                print(f"[E18-B skip existing] {seed}", flush=True)
                continue

        t0 = time.monotonic()
        tables = build_linked_shuffled_tables(seed)
        arms = {arm: run_one_arm_4b(seed, arm, tables[arm]) for arm in ("linked", "shuffled")}

        if phase == "dev" and idx_s == 1:
            rep = run_one_arm_4b(seed, "linked", tables["linked"])
            h1, h2 = c21.canonical_hash(arms["linked"]), c21.canonical_hash(rep)
            c21.save_json(out_dir / "e18b_aa.json", {"passed": h1 == h2, "seed": seed, "hashes": [h1, h2]})
            assert h1 == h2, f"E18-B A/A failed: {h1} != {h2}"
            c21.report_metric(e18b_aa_passed=1)
            print(f"[E18-B A/A PASSED] {h1}", flush=True)

        lnk, shf = arms["linked"], arms["shuffled"]
        v_lnk, v_shf = lnk["base"]["valid"], shf["base"]["valid"]
        d_preq = float(lnk["prequential_bits"] - shf["prequential_bits"])

        lora_dw_strict = (
            (lnk["lora_step_editor"]["exception"]["first_rank_strict"] - lnk["lora_step_editor"]["coherent"]["first_rank_strict"])
            - (shf["lora_step_editor"]["exception"]["first_rank_strict"] - shf["lora_step_editor"]["coherent"]["first_rank_strict"])
        )
        lora_dw_rel = (
            (lnk["lora_step_editor"]["exception"]["first_rank_relative"] - lnk["lora_step_editor"]["coherent"]["first_rank_relative"])
            - (shf["lora_step_editor"]["exception"]["first_rank_relative"] - shf["lora_step_editor"]["coherent"]["first_rank_relative"])
        )
        fisher_dw_strict = (
            (lnk["fisher_col_editor"]["ranks"]["exception"] - lnk["fisher_col_editor"]["ranks"]["coherent"])
            - (shf["fisher_col_editor"]["ranks"]["exception"] - shf["fisher_col_editor"]["ranks"]["coherent"])
        )
        fisher_dw_rel = (
            (lnk["fisher_col_editor"]["ranks_relative"]["exception"] - lnk["fisher_col_editor"]["ranks_relative"]["coherent"])
            - (shf["fisher_col_editor"]["ranks_relative"]["exception"] - shf["fisher_col_editor"]["ranks_relative"]["coherent"])
        )

        dt = round(time.monotonic() - t0, 2)
        rec = {
            "seed": int(seed),
            "phase": phase,
            "model_name": "Qwen/Qwen3-4B-Instruct-2507",
            "protocol_lock_sha256": lock_sha,
            "code_sha256": c21.sha256_file(Path(__file__)),
            "seconds": dt,
            "preq_bits_linked_minus_shuffled": d_preq,
            "both_arms_admissible": bool(v_lnk and v_shf),
            "lora_D_w_strict": int(lora_dw_strict),
            "lora_D_w_relative": int(lora_dw_rel),
            "fisher_D_w_strict": int(fisher_dw_strict),
            "fisher_D_w_relative": int(fisher_dw_rel),
            "lora_linked_tie_cause": classify_tie_cause(
                v_lnk, True, lnk["lora_step_editor"]["exception"]["first_rank_strict"], lnk["lora_step_editor"]["coherent"]["first_rank_strict"]
            ),
            "fisher_linked_tie_cause": classify_tie_cause(
                v_lnk, True, lnk["fisher_col_editor"]["ranks"]["exception"], lnk["fisher_col_editor"]["ranks"]["coherent"]
            ),
            "arms": arms,
        }
        c21.save_json(out_path, rec)
        c21.report_metric(
            seed=seed,
            d_preq_bits=round(d_preq, 2),
            both_admissible=int(v_lnk and v_shf),
            lora_dw_strict=lora_dw_strict,
            fisher_dw_strict=fisher_dw_strict,
            seconds=dt,
        )
        print(
            f"[E18-B {phase}] seed={seed} valid=({int(v_lnk)},{int(v_shf)}) d_preq={d_preq:+.1f}b "
            f"LoRA_Dw={lora_dw_strict:+d}(rel {lora_dw_rel:+d}) Fisher_Dw={fisher_dw_strict:+d}(rel {fisher_dw_rel:+d}) ({dt}s)",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("e18a", "e18b"), required=True)
    ap.add_argument("--phase", choices=("dev", "main"), required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    lock_sha = c21.verify_protocol_lock(HERE)
    c21.assert_zero_template_overlap()
    c21.configure_determinism(4)
    assert torch.cuda.device_count() == 1
    print(f"E18 ({args.part} {args.phase} {args.shard}/{args.num_shards}) versions:", torch.__version__, transformers.__version__, "lock:", lock_sha[:12], flush=True)

    if args.part == "e18a":
        run_e18a(args.phase, args.out, lock_sha, shard=args.shard, num_shards=args.num_shards)
    else:
        run_e18b(args.phase, args.out, lock_sha)


if __name__ == "__main__":
    main()
