"""E16 (Series P21): Blind Pre-Edit Predictor Showdown & Cross-Editor (Fisher vs. Rank-K MEMIT) Evaluation on Pythia-410M.

Stratifies 36 fresh paired L/X worlds (72 models: 211101..211136) across 3 symmetric coupling tiers
m_swap in {0, 2, 4} so empirical winner inversions occur frequently, locks 7 pre-edit predictors
(including Soker, Tutek & Belinkov COLM 2025 intrinsic features and Audit-v2 R(z) contrast) BEFORE editing,
and evaluates both Fisher MLP-column Adam and closed-form rank-K MEMIT associative updates across K in {1,2,4,8,16,32}.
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
from transformers.masking_utils import create_causal_mask

import common21 as c21

HERE = Path(__file__).resolve().parent
EXPECTED_PYTHIA410M_SHA256 = "786bd9bcde112a970e1614807cbb23999482de65fc05c3e0795198719b5e1543"
DEFAULT_PYTHIA410M_DIR = Path(
    os.environ.get(
        "PYTHIA410M_DIR",
        str(HERE.parent / "models" / "pythia-410m-step143000"),
    )
)
ACTIVE_START = 18
DEV_SEEDS = [211001, 211002, 211003]
MAIN_SEEDS = list(range(211101, 211137))


def seed_to_m_swap(seed: int, phase: str) -> int:
    if phase == "dev":
        return (0, 2, 4)[(seed - 211001) % 3]
    idx = seed - 211101
    assert 0 <= idx < 36
    return (0, 2, 4)[idx // 12]


def verify_pythia_sha256(model_dir: Path) -> str:
    act = c21.sha256_file(model_dir / "pytorch_model.bin")
    assert act == EXPECTED_PYTHIA410M_SHA256, f"Pythia-410M SHA256 mismatch: {act}"
    return act


@torch.no_grad()
def cache_prefix_states(lm, tok, texts: list[str], dtype: torch.dtype, device: torch.device, stop_layer: int = ACTIVE_START):
    enc = tok(texts, return_tensors="pt", padding=True).to(device)
    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]
    inputs_embeds = lm.gpt_neox.embed_in(input_ids)
    position_ids = attention_mask.long().cumsum(-1) - 1
    position_ids.masked_fill_(attention_mask == 0, 1)
    causal_mask = create_causal_mask(
        config=lm.config,
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        cache=None,
        position_ids=position_ids,
    )
    h = lm.gpt_neox.emb_dropout(inputs_embeds)
    pos_emb = lm.gpt_neox.rotary_emb(h, position_ids=position_ids)
    h_l12 = None
    for l_idx in range(stop_layer):
        h = lm.gpt_neox.layers[l_idx](
            h,
            attention_mask=causal_mask,
            position_ids=position_ids,
            layer_past=None,
            use_cache=False,
            position_embeddings=pos_emb,
        )
        if l_idx == 11:
            h_l12 = h[:, -1, :].detach().to(torch.float32)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "h_prefix": h.detach().to(dtype),
        "h_l12_last": h_l12,
        "causal_mask": causal_mask,
        "position_ids": position_ids,
        "pos_emb": (pos_emb[0].detach().to(dtype), pos_emb[1].detach().to(dtype)),
    }


def slice_cache(cached: dict, idx_arr, device: torch.device) -> dict:
    idx = torch.as_tensor(idx_arr, dtype=torch.long, device=device)
    cm = cached["causal_mask"][idx] if cached["causal_mask"] is not None and cached["causal_mask"].shape[0] > 1 else cached["causal_mask"]
    pe = (
        cached["pos_emb"][0][idx] if cached["pos_emb"][0].shape[0] > 1 else cached["pos_emb"][0],
        cached["pos_emb"][1][idx] if cached["pos_emb"][1].shape[0] > 1 else cached["pos_emb"][1],
    )
    return {
        "input_ids": cached["input_ids"][idx],
        "attention_mask": cached["attention_mask"][idx],
        "h_prefix": cached["h_prefix"][idx],
        "h_l12_last": cached["h_l12_last"][idx] if cached.get("h_l12_last") is not None else None,
        "causal_mask": cm,
        "position_ids": cached["position_ids"][idx],
        "pos_emb": pe,
    }


def forward_tail_last_hidden(lm, cached: dict, idx=None, start_layer: int = ACTIVE_START) -> torch.Tensor:
    if idx is None:
        h = cached["h_prefix"]
        cm = cached["causal_mask"]
        pid = cached["position_ids"]
        pe = cached["pos_emb"]
    else:
        h = cached["h_prefix"][idx]
        cm = cached["causal_mask"][idx] if cached["causal_mask"] is not None and cached["causal_mask"].shape[0] > 1 else cached["causal_mask"]
        pid = cached["position_ids"][idx]
        pe = (
            cached["pos_emb"][0][idx] if cached["pos_emb"][0].shape[0] > 1 else cached["pos_emb"][0],
            cached["pos_emb"][1][idx] if cached["pos_emb"][1].shape[0] > 1 else cached["pos_emb"][1],
        )
    for l_idx in range(start_layer, lm.config.num_hidden_layers):
        h = lm.gpt_neox.layers[l_idx](
            h,
            attention_mask=cm,
            position_ids=pid,
            layer_past=None,
            use_cache=False,
            position_embeddings=pe,
        )
    return lm.gpt_neox.final_layer_norm(h[:, -1, :])


def last_token_ce_loss(lm, h_last: torch.Tensor, target_ids: torch.Tensor, weights: torch.Tensor | None = None):
    logits = lm.get_output_embeddings()(h_last)
    per_ex = F.cross_entropy(logits, target_ids, reduction="none")
    if weights is None:
        return per_ex.mean(), per_ex
    return (per_ex * weights).sum(), per_ex


@torch.no_grad()
def sync_top_layers_to_bf16(lm_fp32, lm_bf16, mlp_down_only: bool = False) -> None:
    for l_idx in range(ACTIVE_START, lm_fp32.config.num_hidden_layers):
        if mlp_down_only:
            src_w = lm_fp32.gpt_neox.layers[l_idx].mlp.dense_4h_to_h.weight.detach()
            lm_bf16.gpt_neox.layers[l_idx].mlp.dense_4h_to_h.weight.copy_(src_w.to(torch.bfloat16))
        else:
            src_sd = lm_fp32.gpt_neox.layers[l_idx].state_dict()
            dst_blk = lm_bf16.gpt_neox.layers[l_idx]
            for k, p_dst in dst_blk.named_parameters():
                p_dst.copy_(src_sd[k].to(torch.bfloat16))


@torch.no_grad()
def cached_tokens(lm_bf16, cache: dict) -> torch.Tensor:
    h = forward_tail_last_hidden(lm_bf16, cache)
    return lm_bf16.get_output_embeddings()(h).argmax(-1)


@torch.no_grad()
def full_tokens(lm_bf16, cache: dict) -> torch.Tensor:
    out = lm_bf16.gpt_neox(
        input_ids=cache["input_ids"],
        attention_mask=cache["attention_mask"],
        position_ids=cache["position_ids"],
        use_cache=False,
        return_dict=True,
    )
    return lm_bf16.get_output_embeddings()(out.last_hidden_state[:, -1, :]).argmax(-1)


@torch.no_grad()
def eval_real_facts_bf16(lm_bf16, tok, real_cache_bf16: dict) -> int:
    h_last = forward_tail_last_hidden(lm_bf16, real_cache_bf16)
    pred_ids = lm_bf16.get_output_embeddings()(h_last).argmax(dim=-1).cpu().tolist()
    hits = 0
    for pid, (_, ans) in zip(pred_ids, c21.REAL_FACTS):
        hits += int(tok.decode([pid]).strip().lower().startswith(ans.lower()[:4]))
    return hits


@torch.no_grad()
def eval_greedy_free_gen_target(lm_bf16, tok, test_target_prompts: list[str], desired_words_84: list[str]) -> float:
    """Multi-token greedy free generation (`max_new_tokens=3`) on all 84 held-out test prompts for Aldoria."""
    dev = next(lm_bf16.parameters()).device
    enc = tok(test_target_prompts, return_tensors="pt", padding=True).to(dev)
    gen = lm_bf16.generate(
        input_ids=enc["input_ids"],
        attention_mask=enc["attention_mask"],
        max_new_tokens=3,
        do_sample=False,
        pad_token_id=tok.eos_token_id,
    )
    in_len = enc["input_ids"].shape[1]
    hits = 0
    for i, want in enumerate(desired_words_84):
        txt = tok.decode(gen[i, in_len:]).strip().lower()
        first_w = txt.split()[0].rstrip(".,;:!?\"'") if txt.split() else ""
        hits += int(first_w == want.lower())
    return float(hits / len(desired_words_84))


def train_world_into_bf16(stock_top: dict, lm, tok, table: np.ndarray, tr_cache: dict, real_cache: dict, real_ids: torch.Tensor, seed: int, steps: int = 336):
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
    for l_idx in range(ACTIVE_START, lm.config.num_hidden_layers):
        blk = lm.gpt_neox.layers[l_idx]
        for mod in (blk.attention.query_key_value, blk.attention.dense, blk.mlp.dense_h_to_4h, blk.mlp.dense_4h_to_h):
            out_f, in_f = mod.weight.shape
            a_p = (torch.randn((rank, in_f), generator=rng_t, dtype=torch.float32) * (1.0 / math.sqrt(in_f))).to(device).requires_grad_(True)
            b_p = torch.zeros((out_f, rank), dtype=torch.float32, device=device, requires_grad=True)
            adapters.append((mod, a_p, b_p))
            handles.append(mod.register_forward_hook((lambda ap, bp: lambda _m, inp, out: out + ((inp[0] @ ap.T) @ bp.T))(a_p, b_p)))

    _, tr_words, _ = c21.build_split_examples(table, "train")
    tr_target_ids = c21.encode_word_ids(tok, tr_words, device)
    opt = torch.optim.AdamW([p for _, a_p, b_p in adapters for p in (a_p, b_p)], lr=1.35e-3, weight_decay=0.06)
    n_tr = len(tr_words)
    n_real = len(c21.REAL_FACTS)
    n_epochs = max(1, steps // (n_tr // 64))
    total_steps = n_epochs * (n_tr // 64)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=2.0e-4)
    np_rng = np.random.default_rng(seed * 10 + 99)

    losses = []
    try:
        for _ in range(n_epochs):
            perm = np_rng.permutation(n_tr)
            for b_start in range(0, n_tr, 64):
                idx = torch.as_tensor(perm[b_start : b_start + 64], dtype=torch.long, device=device)
                r_idx = torch.as_tensor(np_rng.choice(n_real, size=12, replace=False), dtype=torch.long, device=device)
                opt.zero_grad(set_to_none=True)
                h_w = forward_tail_last_hidden(lm, tr_cache, idx)
                loss_w, _ = last_token_ce_loss(lm, h_w, tr_target_ids[idx])
                losses.append(float(loss_w.detach().item()))
                h_r = forward_tail_last_hidden(lm, real_cache, r_idx)
                loss_r, _ = last_token_ce_loss(lm, h_r, real_ids[r_idx])
                (loss_w + 0.20 * loss_r).backward()
                opt.step()
                sched.step()
    finally:
        for h in handles:
            h.remove()

    with torch.no_grad():
        for mod, a_p, b_p in adapters:
            merged = (mod.weight.detach() + (b_p.detach() @ a_p.detach())).to(torch.bfloat16).float()
            mod.weight.copy_(merged)
    return tr_target_ids, float(np.mean(losses[-7:]))


def compute_mlp_neuron_fisher(lm, tr_cache: dict, tr_target_ids: torch.Tensor) -> torch.Tensor:
    device = next(lm.parameters()).device
    mlp_weights = [lm.gpt_neox.layers[l].mlp.dense_4h_to_h.weight for l in range(ACTIVE_START, lm.config.num_hidden_layers)]
    for w in mlp_weights:
        w.requires_grad_(True)
    fisher_cols = [torch.zeros(w.shape[1], dtype=torch.float64, device=device) for w in mlp_weights]
    for e_id in range(1, 16):
        sub_idx = torch.arange(e_id * 28, (e_id + 1) * 28, dtype=torch.long, device=device)
        lm.zero_grad(set_to_none=True)
        h_sub = forward_tail_last_hidden(lm, tr_cache, sub_idx)
        loss, _ = last_token_ce_loss(lm, h_sub, tr_target_ids[sub_idx])
        loss.backward()
        for l_i, w in enumerate(mlp_weights):
            fisher_cols[l_i] += w.grad.detach().double().pow(2).sum(dim=0) / 15.0
    for w in mlp_weights:
        w.requires_grad_(False)
    lm.zero_grad(set_to_none=True)
    return torch.cat(fisher_cols, dim=0)


def extract_preedit_geometry_and_intrinsic(
    lm,
    tok,
    table: np.ndarray,
    tr_cache: dict,
    fisher_diag: torch.Tensor,
    structure: str,
) -> tuple[dict, list[np.ndarray], np.ndarray]:
    """Compute Fisher-whitened 7x7 Gram matrix, Soker et al. (COLM 2025) logit-lens features,
    and MLP associative keys on all 448 training prompts BEFORE any edit runs."""
    device = next(lm.parameters()).device
    f_tilde = fisher_diag + 0.01 * fisher_diag.mean() + 1e-18  # [6 * 4096]
    inv_sqrt_f = (1.0 / torch.sqrt(f_tilde)).view(6, -1)        # [6, 4096]

    shift_all = table.copy()
    shift_all[0, :] ^= 1
    old_ids = c21.encode_word_ids(tok, c21.build_split_examples(table, "train")[1][:28], device)
    opp_ids = c21.encode_word_ids(tok, c21.build_split_examples(shift_all, "train")[1][:28], device)

    # 1. Soker et al. (COLM 2025) intrinsic features: L12, L18 logit-lens & L24 final margins/log-probs/entropies
    with torch.no_grad():
        h12_norm = lm.gpt_neox.final_layer_norm(tr_cache["h_l12_last"][:28])
        h18_norm = lm.gpt_neox.final_layer_norm(tr_cache["h_prefix"][:28, -1, :])
        h24_norm = forward_tail_last_hidden(lm, tr_cache, torch.arange(28, device=device))
        logits12 = lm.get_output_embeddings()(h12_norm).float()
        logits18 = lm.get_output_embeddings()(h18_norm).float()
        logits24 = lm.get_output_embeddings()(h24_norm).float()
        logp12 = torch.log_softmax(logits12, dim=-1)
        logp18 = torch.log_softmax(logits18, dim=-1)
        logp24 = torch.log_softmax(logits24, dim=-1)
        probs24 = torch.softmax(logits24, dim=-1)
        ent24 = -(probs24 * logp24).sum(dim=-1)

        # Prompt-level target residual delta vectors for MEMIT
        w_u = lm.get_output_embeddings().weight.detach().float()
        rms_h = h24_norm.float().pow(2).mean(dim=-1, keepdim=True).sqrt()
        prompt_margins = (logits24[torch.arange(28, device=device), opp_ids] - logits24[torch.arange(28, device=device), old_ids])
        u_dirs = w_u[opp_ids] - w_u[old_ids]  # [28, d_model]
        u_hat = u_dirs / (u_dirs.pow(2).sum(dim=-1, keepdim=True) + 1e-12)
        deficits = torch.clamp(1.0 - prompt_margins, min=0.5).unsqueeze(-1)
        base_memit_deltas = ((0.30 * rms_h * deficits * u_hat) / 6.0).cpu().numpy()  # [28, d_model]

        # Capture MLP associative keys K_all [448, 4096] across layers 18..23 in one pass
        captured_keys = [None] * 6
        hooks = []
        for l_off in range(6):
            mod = lm.gpt_neox.layers[ACTIVE_START + l_off].mlp.dense_4h_to_h
            hooks.append(
                mod.register_forward_hook(
                    (lambda lo: lambda _m, inp, _out: captured_keys.__setitem__(lo, inp[0][:, -1, :].detach().float().cpu().numpy()))(l_off)
                )
            )
        try:
            _ = forward_tail_last_hidden(lm, tr_cache)
        finally:
            for h in hooks:
                h.remove()

    l12_flip_lp, l18_flip_lp, l24_flip_lp, margins_train, entropies = [], [], [], [], []
    for r in range(7):
        sl = slice(4 * r, 4 * (r + 1))
        idx4 = torch.arange(4 * r, 4 * (r + 1), device=device)
        l12_flip_lp.append(float(logp12[idx4, opp_ids[sl]].mean().item()))
        l18_flip_lp.append(float(logp18[idx4, opp_ids[sl]].mean().item()))
        l24_flip_lp.append(float(logp24[idx4, opp_ids[sl]].mean().item()))
        margins_train.append(float(prompt_margins[sl].mean().item()))
        entropies.append(float(ent24[sl].mean().item()))

    # 2. Exact Fisher-whitened Jacobian J_tilde [7, P] and 7x7 Gram matrix H_raw = J_tilde @ J_tilde.T
    mlp_weights = [lm.gpt_neox.layers[ACTIVE_START + l_off].mlp.dense_4h_to_h.weight for l_off in range(6)]
    for w in mlp_weights:
        w.requires_grad_(True)
    whitened_grads = []
    for r in range(7):
        idx4 = torch.arange(4 * r, 4 * (r + 1), dtype=torch.long, device=device)
        lm.zero_grad(set_to_none=True)
        h_r = forward_tail_last_hidden(lm, tr_cache, idx4)
        logits_r = lm.get_output_embeddings()(h_r).float()
        margin_r = (logits_r[torch.arange(4, device=device), opp_ids[idx4]] - logits_r[torch.arange(4, device=device), old_ids[idx4]]).mean()
        margin_r.backward()
        parts = []
        for l_off, w in enumerate(mlp_weights):
            # Scale each column c by F_tilde_c^{-1/2}
            g_w = w.grad.detach().double() * inv_sqrt_f[l_off].unsqueeze(0)
            parts.append(g_w.reshape(-1))
        whitened_grads.append(torch.cat(parts, dim=0))
    for w in mlp_weights:
        w.requires_grad_(False)
    lm.zero_grad(set_to_none=True)

    j_mat = torch.stack(whitened_grads, dim=0)  # [7, 25165824] float64 on GPU
    gram_raw = (j_mat @ j_mat.T).cpu().numpy()
    del j_mat, whitened_grads

    pred_bundle = c21.score_blind_predictors(
        gram_raw=gram_raw,
        margins_train=margins_train,
        l24_flip_logp=l24_flip_lp,
        l18_lens_flip_logp=l18_flip_lp,
        structure=structure,
    )
    pred_bundle["intrinsic"] = {
        "margins_train": margins_train,
        "l24_flip_logp": l24_flip_lp,
        "l18_lens_flip_logp": l18_flip_lp,
        "l12_lens_flip_logp": l12_flip_lp,
        "l24_entropy": entropies,
    }
    return pred_bundle, captured_keys, base_memit_deltas


def run_fisher_editor(
    lm,
    bf,
    base_mlp: list[torch.Tensor],
    caches: dict,
    table: np.ndarray,
    tok,
    fisher_diag: torch.Tensor,
    kind: str,
    seed: int,
    dev_base: torch.Tensor,
    dev_opp: torch.Tensor,
    dev_keep: torch.Tensor,
) -> list[dict]:
    device = next(lm.parameters()).device
    target = c21.encode_word_ids(tok, c21.build_split_examples(c21.desired_table(table, kind), "train")[1], device)
    n = 28
    rng = np.random.default_rng(510 + seed)
    ret = np.concatenate([rng.choice(28, size=3, replace=False) + 28 * ent for ent in range(1, 16)])
    idx = np.r_[np.arange(n), ret]
    edit_cache = slice_cache(caches["train"], idx, device)
    weights = torch.empty(len(idx), device=device)
    weights[:n] = 0.5 / n
    weights[n:] = 0.5 / len(ret)

    mlp_mods = [lm.gpt_neox.layers[ACTIVE_START + l_off].mlp.dense_4h_to_h for l_off in range(6)]
    mlp_params = [m.weight for m in mlp_mods]
    for p, w in zip(mlp_params, base_mlp):
        p.data.copy_(w)
        p.requires_grad_(True)
    lm.zero_grad(set_to_none=True)
    h = forward_tail_last_hidden(lm, caches["train"], torch.arange(n, device=device))
    loss, _ = last_token_ce_loss(lm, h, target[:n])
    loss.backward()
    g = torch.cat([p.grad.detach().double().square().sum(0).sqrt() for p in mlp_params])
    for p in mlp_params:
        p.requires_grad_(False)
    lm.zero_grad(set_to_none=True)

    f_tilde = fisher_diag + 0.01 * fisher_diag.mean() + 1e-18
    order = np.argsort(-(g / torch.sqrt(f_tilde)).cpu().numpy(), kind="stable")

    n_per_layer = base_mlp[0].shape[1]
    out_dim = base_mlp[0].shape[0]
    edit_targets = target[torch.as_tensor(idx, device=device)]

    candidates = []
    for b_k in c21.BUDGETS:
        with torch.no_grad():
            for p, b in zip(mlp_params, base_mlp):
                p.copy_(b)
            sync_top_layers_to_bf16(lm, bf, mlp_down_only=True)

        cols_by_layer = [[] for _ in range(6)]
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
                    mlp_mods[l_off].register_forward_hook(
                        (lambda c_idx, d_p: lambda _m, inp, out: out + inp[0][..., c_idx] @ d_p.T)(cols_t, dw)
                    )
                )

        first_l_off = min(l_off for l_off, _, _ in active_deltas)
        first_layer = ACTIVE_START + first_l_off
        if first_l_off > 0:
            with torch.no_grad():
                h_mid = edit_cache["h_prefix"]
                for l_idx in range(ACTIVE_START, first_layer):
                    h_mid = lm.gpt_neox.layers[l_idx](
                        h_mid,
                        attention_mask=edit_cache["causal_mask"],
                        position_ids=edit_cache["position_ids"],
                        layer_past=None,
                        use_cache=False,
                        position_embeddings=edit_cache["pos_emb"],
                    )
            sub_cache = dict(edit_cache, h_prefix=h_mid.detach())
        else:
            sub_cache = edit_cache

        opt = torch.optim.Adam([dw for _, _, dw in active_deltas], lr=0.018)
        try:
            for step in range(1, max(c21.EDIT_STEPS) + 1):
                opt.zero_grad(set_to_none=True)
                h_ed = forward_tail_last_hidden(lm, sub_cache, start_layer=first_layer)
                loss_e, _ = last_token_ce_loss(lm, h_ed, edit_targets, weights=weights)
                loss_e.backward()
                opt.step()

                if step in c21.EDIT_STEPS:
                    with torch.no_grad():
                        l0_bf16 = 0
                        l2_sq = 0.0
                        snap_deltas = []
                        for l_off, b_clone in enumerate(base_mlp):
                            bf.gpt_neox.layers[ACTIVE_START + l_off].mlp.dense_4h_to_h.weight.copy_(b_clone.to(torch.bfloat16))
                        for l_off, cols_t, dw in active_deltas:
                            b_sub = base_mlp[l_off][:, cols_t]
                            upd_bf16 = (b_sub + dw.detach()).to(torch.bfloat16)
                            bf.gpt_neox.layers[ACTIVE_START + l_off].mlp.dense_4h_to_h.weight[:, cols_t] = upd_bf16
                            l0_bf16 += int((b_sub.to(torch.bfloat16).view(torch.uint16) != upd_bf16.view(torch.uint16)).sum().item())
                            diff = upd_bf16.float() - b_sub
                            l2_sq += float(diff.double().pow(2).sum().item())
                            snap_deltas.append((l_off, cols_t.detach().clone(), upd_bf16.detach().clone()))

                        dev_ev, _ = c21.score_predictions_from_tokens(cached_tokens(bf, caches["dev"]), dev_base, dev_opp, dev_keep)
                        candidates.append({
                            "budget_k": int(b_k),
                            "step": int(step),
                            "bf16_l0": int(l0_bf16),
                            "l2": float(math.sqrt(l2_sq)),
                            "dev": dev_ev,
                            "_snap_cols": snap_deltas,
                        })
        finally:
            for h in handles:
                h.remove()

    with torch.no_grad():
        for p, b in zip(mlp_params, base_mlp):
            p.copy_(b)
        sync_top_layers_to_bf16(lm, bf, mlp_down_only=True)
    return [c21.pick_best_dev_candidate(candidates, k, kind) for k in c21.BUDGETS]


@torch.no_grad()
def run_memit_editor(
    bf,
    base_mlp: list[torch.Tensor],
    caches: dict,
    right_qr_by_layer: list[tuple[np.ndarray, np.ndarray]],
    base_memit_deltas: np.ndarray,
    kind: str,
    dev_base: torch.Tensor,
    dev_opp: torch.Tensor,
    dev_keep: torch.Tensor,
) -> list[dict]:
    """Closed-form covariance-regularized rank-K MEMIT associative editor across layers 18..23."""
    device = base_mlp[0].device
    active_set = set(c21.MASKS_3OF7[kind])
    masked_deltas = np.zeros_like(base_memit_deltas)
    for r in range(7):
        if r in active_set:
            masked_deltas[4 * r : 4 * (r + 1), :] = base_memit_deltas[4 * r : 4 * (r + 1), :]

    factors = c21.compute_memit_layer_factors_from_qr(right_qr_by_layer, masked_deltas)
    # Global singular components across all 6 layers sorted by singular value descending
    comp_pool = []
    for l_off, (u_mat, s_vec, vt_mat) in enumerate(factors):
        for r_i, sv in enumerate(s_vec):
            if sv > 1e-12:
                comp_pool.append((float(sv), l_off, r_i))
    comp_pool.sort(key=lambda t: (-t[0], t[1], t[2]))

    candidates = []
    for b_k in c21.BUDGETS:
        chosen = comp_pool[:b_k]
        by_layer = [[] for _ in range(6)]
        for _, l_off, r_i in chosen:
            by_layer[l_off].append(r_i)

        unit_dw_by_layer = {}
        for l_off, r_indices in enumerate(by_layer):
            if r_indices:
                u_mat, s_vec, vt_mat = factors[l_off]
                dw_np = (u_mat[:, r_indices] * s_vec[r_indices][None, :]) @ vt_mat[r_indices, :]
                unit_dw_by_layer[l_off] = torch.from_numpy(dw_np.astype(np.float32)).to(device)

        for g_idx, alpha in enumerate(c21.MEMIT_GAINS, 1):
            l0_bf16 = 0
            l2_sq = 0.0
            snap_full = {}
            for l_off, b_clone in enumerate(base_mlp):
                if l_off in unit_dw_by_layer:
                    upd_bf16 = (b_clone + float(alpha) * unit_dw_by_layer[l_off]).to(torch.bfloat16)
                    bf.gpt_neox.layers[ACTIVE_START + l_off].mlp.dense_4h_to_h.weight.copy_(upd_bf16)
                    l0_bf16 += int((b_clone.to(torch.bfloat16).view(torch.uint16) != upd_bf16.view(torch.uint16)).sum().item())
                    diff = upd_bf16.float() - b_clone
                    l2_sq += float(diff.double().pow(2).sum().item())
                    snap_full[l_off] = upd_bf16
                else:
                    bf.gpt_neox.layers[ACTIVE_START + l_off].mlp.dense_4h_to_h.weight.copy_(b_clone.to(torch.bfloat16))

            dev_ev, _ = c21.score_predictions_from_tokens(cached_tokens(bf, caches["dev"]), dev_base, dev_opp, dev_keep)
            candidates.append({
                "budget_k": int(b_k),
                "step": int(g_idx),
                "gain_alpha": float(alpha),
                "bf16_l0": int(l0_bf16),
                "l2": float(math.sqrt(l2_sq)),
                "dev": dev_ev,
                "_snap_full": snap_full,
            })

    for l_off, b_clone in enumerate(base_mlp):
        bf.gpt_neox.layers[ACTIVE_START + l_off].mlp.dense_4h_to_h.weight.copy_(b_clone.to(torch.bfloat16))
    return [c21.pick_best_dev_candidate(candidates, k, kind) for k in c21.BUDGETS]


@torch.no_grad()
def evaluate_editor_on_test(
    lm,
    bf,
    tok,
    base_mlp: list[torch.Tensor],
    caches: dict,
    table: np.ndarray,
    selected_by_kind: dict[str, list[dict]],
    test_base: torch.Tensor,
    test_opp: torch.Tensor,
    tkeep: torch.Tensor,
    valid: bool,
    test_target_prompts: list[str],
) -> dict[str, Any]:
    rows = {}
    ranks = {}
    dev_selected_test = {}
    for kind, cands in selected_by_kind.items():
        rows[kind] = []
        desired_words_84 = c21.build_split_examples(c21.desired_table(table, kind), "test")[1][:84]
        first_dev_idx = next((i for i, c in enumerate(cands) if valid and c21.passed_edit(c["dev"], kind)), None)

        for idx_k, cand in enumerate(cands):
            for l_off, b_clone in enumerate(base_mlp):
                bf.gpt_neox.layers[ACTIVE_START + l_off].mlp.dense_4h_to_h.weight.copy_(b_clone.to(torch.bfloat16))
            if "_snap_cols" in cand:
                for l_off, cols_t, upd_bf16 in cand["_snap_cols"]:
                    bf.gpt_neox.layers[ACTIVE_START + l_off].mlp.dense_4h_to_h.weight[:, cols_t] = upd_bf16
            elif "_snap_full" in cand:
                for l_off, upd_bf16 in cand["_snap_full"].items():
                    bf.gpt_neox.layers[ACTIVE_START + l_off].mlp.dense_4h_to_h.weight.copy_(upd_bf16)

            pred = torch.cat([full_tokens(bf, caches["target"]), cached_tokens(bf, caches["other"])])
            ev, _ = c21.score_predictions_from_tokens(pred, test_base, test_opp, tkeep)
            ev["real"] = eval_real_facts_bf16(bf, tok, caches["real_eval"])
            if idx_k == first_dev_idx or (first_dev_idx is None and idx_k == 0):
                ev["free_gen_target_acc"] = eval_greedy_free_gen_target(bf, tok, test_target_prompts, desired_words_84)
            clean = {k: v for k, v in cand.items() if not k.startswith("_")}
            succ = bool(valid and c21.passed_edit(ev, kind))
            dev_succ = bool(valid and c21.passed_edit(cand["dev"], kind))
            rows[kind].append(dict(**clean, dev_pass=dev_succ, test=ev, success=succ))

        ranks[kind] = next((i for i, q in enumerate(rows[kind]) if q["success"]), len(c21.BUDGETS))
        if first_dev_idx is not None:
            chosen_row = rows[kind][first_dev_idx]
            dev_selected_test[kind] = {
                "dev_found": True,
                "selected_k": int(chosen_row["budget_k"]),
                "selected_rank_idx": int(first_dev_idx),
                "test_success": bool(chosen_row["success"]),
                "l2": float(chosen_row["l2"]),
                "retention": float(c21.retained_frac(chosen_row["test"])),
                "free_gen_target_acc": float(chosen_row["test"]["free_gen_target_acc"]),
            }
        else:
            dev_selected_test[kind] = {
                "dev_found": False,
                "selected_k": None,
                "selected_rank_idx": len(c21.BUDGETS),
                "test_success": False,
                "l2": None,
                "retention": float(c21.retained_frac(rows[kind][0]["test"])),
                "free_gen_target_acc": float(rows[kind][0]["test"]["free_gen_target_acc"]),
            }

    for l_off, b_clone in enumerate(base_mlp):
        lm.gpt_neox.layers[ACTIVE_START + l_off].mlp.dense_4h_to_h.weight.copy_(b_clone)
        bf.gpt_neox.layers[ACTIVE_START + l_off].mlp.dense_4h_to_h.weight.copy_(b_clone.to(torch.bfloat16))
    return {"edits": rows, "ranks": ranks, "dev_selected": dev_selected_test}


def run_single_model(lm, bf, tok, stock_top: dict, caches: dict, seed: int, structure: str, m_swap: int, test_target_prompts: list[str]) -> dict:
    device = next(lm.parameters()).device
    tbl_info = c21.build_graded_lx_tables(seed, m_swap=m_swap)
    table = tbl_info[structure]
    tr_target_ids, final_train_loss = train_world_into_bf16(
        stock_top, lm, tok, table, caches["train"], caches["real"], caches["real_ids"], seed
    )
    sync_top_layers_to_bf16(lm, bf)

    shift = table.copy()
    shift[0, :] ^= 1
    dev_base = c21.encode_word_ids(tok, c21.build_split_examples(table, "dev")[1], device)
    dev_opp = c21.encode_word_ids(tok, c21.build_split_examples(shift, "dev")[1], device)
    dev_ev, dev_keep = c21.score_predictions_from_tokens(cached_tokens(bf, caches["dev"]), dev_base, dev_opp, None)

    base_mlp = [lm.gpt_neox.layers[ACTIVE_START + l_off].mlp.dense_4h_to_h.weight.detach().clone() for l_off in range(6)]
    fisher_diag = compute_mlp_neuron_fisher(lm, caches["train"], tr_target_ids)

    # Lock pre-edit Gram matrix, Soker et al. intrinsic features, and all 7 blind predictors BEFORE editing!
    preedit, captured_keys, base_memit_deltas = extract_preedit_geometry_and_intrinsic(
        lm, tok, table, caches["train"], fisher_diag, structure
    )

    # Evaluate test baseline once
    test_base = c21.encode_word_ids(tok, c21.build_split_examples(table, "test")[1], device)
    test_opp = c21.encode_word_ids(tok, c21.build_split_examples(shift, "test")[1], device)
    f0 = full_tokens(bf, caches["target"])
    f1 = full_tokens(bf, caches["other"])
    u0 = cached_tokens(bf, caches["target"])
    v0 = cached_tokens(bf, caches["other"])
    test_ev, tkeep = c21.score_predictions_from_tokens(torch.cat([f0, v0]), test_base, test_opp, None)
    valid = bool(c21.base_admissible(dev_ev) and c21.base_admissible(test_ev))
    base_record = {
        "dev": dev_ev,
        "test": test_ev,
        "valid": valid,
        "final_train_loss": final_train_loss,
        "cache_mismatch_target": int((u0 != f0).sum().item()),
        "cache_mismatch_other": int((v0 != f1).sum().item()),
        "real": eval_real_facts_bf16(bf, tok, caches["real_eval"]),
    }

    # Editor A: Fisher MLP-column Adam editor (P, Q, S)
    fisher_sel = {
        kind: run_fisher_editor(lm, bf, base_mlp, caches, table, tok, fisher_diag, kind, seed, dev_base, dev_opp, dev_keep)
        for kind in ("P", "Q", "S")
    }
    fisher_res = evaluate_editor_on_test(
        lm, bf, tok, base_mlp, caches, table, fisher_sel, test_base, test_opp, tkeep, valid, test_target_prompts
    )

    # Editor B: Closed-form covariance-regularized rank-K MEMIT associative editor (P, Q, S)
    right_qr_by_layer = c21.precompute_memit_right_qr(captured_keys, device=device)
    memit_sel = {
        kind: run_memit_editor(bf, base_mlp, caches, right_qr_by_layer, base_memit_deltas, kind, dev_base, dev_opp, dev_keep)
        for kind in ("P", "Q", "S")
    }
    memit_res = evaluate_editor_on_test(
        lm, bf, tok, base_mlp, caches, table, memit_sel, test_base, test_opp, tkeep, valid, test_target_prompts
    )

    return {
        "seed": int(seed),
        "structure": structure,
        "m_swap": int(m_swap),
        "table_within_corr": tbl_info["table_within_corr"],
        "table_cross_abs_corr": tbl_info["table_cross_abs_corr"],
        "base": base_record,
        "preedit": preedit,
        "editors": {
            "fisher_col": fisher_res,
            "memit_kv": memit_res,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("dev", "main"), required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    lock_sha = c21.verify_protocol_lock(HERE)
    c21.assert_zero_template_overlap()
    c21.configure_determinism(4)
    assert torch.cuda.device_count() == 1, f"Expected 1 exclusive CUDA device, saw {torch.cuda.device_count()}"
    device = torch.device("cuda:0")
    ckpt_sha = verify_pythia_sha256(DEFAULT_PYTHIA410M_DIR)
    print("E16 versions:", torch.__version__, transformers.__version__, np.__version__, "lock:", lock_sha[:12], flush=True)

    all_seeds = DEV_SEEDS if args.phase == "dev" else MAIN_SEEDS
    my_seeds = all_seeds[args.shard :: args.num_shards]
    for sd in all_seeds:
        _ = c21.build_graded_lx_tables(sd, m_swap=seed_to_m_swap(sd, args.phase))

    tok = AutoTokenizer.from_pretrained(DEFAULT_PYTHIA410M_DIR, local_files_only=True)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    lm = AutoModelForCausalLM.from_pretrained(DEFAULT_PYTHIA410M_DIR, local_files_only=True, dtype=torch.float32).to(device).eval()
    lm.requires_grad_(False)
    bf = copy.deepcopy(lm).to(torch.bfloat16).eval()
    stock_top = {
        k: p.detach().clone()
        for k, p in lm.named_parameters()
        if any(k.startswith(f"gpt_neox.layers.{i}.") for i in range(ACTIVE_START, 24))
    }

    dummy = np.zeros((16, 7), dtype=np.int64)
    prompts = {sp: c21.build_split_examples(dummy, sp)[0] for sp in ("train", "dev", "test")}
    real_q = [q for q, _ in c21.REAL_FACTS]
    caches = {
        "train": cache_prefix_states(lm, tok, prompts["train"], torch.float32, device),
        "dev": cache_prefix_states(bf, tok, prompts["dev"], torch.bfloat16, device),
        "test": cache_prefix_states(bf, tok, prompts["test"], torch.bfloat16, device),
        "real": cache_prefix_states(lm, tok, real_q, torch.float32, device),
        "real_eval": cache_prefix_states(bf, tok, real_q, torch.bfloat16, device),
        "real_ids": c21.encode_word_ids(tok, [a for _, a in c21.REAL_FACTS], device, single_token_strict=False),
    }
    caches["target"] = slice_cache(caches["test"], np.arange(84), device)
    caches["other"] = slice_cache(caches["test"], np.arange(84, 1344), device)
    test_target_prompts = prompts["test"][:84]

    args.out.mkdir(parents=True, exist_ok=True)
    for idx_s, seed in enumerate(my_seeds, 1):
        out_path = args.out / f"e16_{args.phase}_{seed}.json"
        if out_path.exists() and args.phase == "main":
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            if prev.get("seed") == seed and prev.get("protocol_lock_sha256") == lock_sha:
                print(f"[E16 skip existing] {seed}", flush=True)
                continue

        t0 = time.monotonic()
        m_swap = seed_to_m_swap(seed, args.phase)
        models = [run_single_model(lm, bf, tok, stock_top, caches, seed, st, m_swap, test_target_prompts) for st in ("L", "X")]

        if args.phase == "dev" and idx_s == 1:
            rep = run_single_model(lm, bf, tok, stock_top, caches, seed, "L", m_swap, test_target_prompts)
            h1, h2 = c21.canonical_hash(models[0]), c21.canonical_hash(rep)
            aa_obj = {"passed": h1 == h2, "seed": seed, "hashes": [h1, h2], "ckpt_sha256": ckpt_sha}
            c21.save_json(args.out / "e16_aa.json", aa_obj)
            assert h1 == h2, f"E16 A/A determinism failed: {h1} != {h2}"
            c21.report_metric(e16_aa_passed=1)
            print(f"[E16 A/A PASSED] {h1}", flush=True)

        dt = round(time.monotonic() - t0, 2)
        pair_rec = {
            "seed": int(seed),
            "phase": args.phase,
            "m_swap": int(m_swap),
            "protocol_lock_sha256": lock_sha,
            "ckpt_sha256": ckpt_sha,
            "code_sha256": c21.sha256_file( Path(__file__) ),
            "seconds": dt,
            "models": models,
        }
        c21.save_json(out_path, pair_rec)
        f_ranks = [(m["editors"]["fisher_col"]["ranks"]["P"], m["editors"]["fisher_col"]["ranks"]["Q"]) for m in models]
        m_ranks = [(m["editors"]["memit_kv"]["ranks"]["P"], m["editors"]["memit_kv"]["ranks"]["Q"]) for m in models]
        c21.report_metric(
            seed=seed,
            m_swap=m_swap,
            fisher_L_B=f_ranks[0][1] - f_ranks[0][0],
            fisher_X_B=f_ranks[1][0] - f_ranks[1][1],
            memit_L_B=m_ranks[0][1] - m_ranks[0][0],
            memit_X_B=m_ranks[1][0] - m_ranks[1][1],
            seconds=dt,
        )
        print(f"[E16 {args.phase}] seed={seed} swap={m_swap} fisher={f_ranks} memit={m_ranks} ({dt}s)", flush=True)


if __name__ == "__main__":
    main()
