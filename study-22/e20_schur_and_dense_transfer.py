"""E20 (Series P22): High-Power Cross-Family Transfer on Full-Attention Qwen3-4B & Llama-3.1-8B (E20-A)
and Prospective Schur-Complement Collateral Collision Test Separating C_unit(z) from within_cos (E20-B).

Part E20-A (`--part e20a`, `--model {qwen3_4b|llama31_8b}`):
  - Qwen/Qwen3-4B-Instruct-2507: 36 paired L/X worlds = 72 checkpoints (24 full-coupling m_swap=0 pairs
    220301..220324 + 12 zero-coupling m_swap=4 pairs 220325..220336).
  - meta-llama/Llama-3.1-8B: 12 paired L/X worlds = 24 checkpoints at full coupling m_swap=0 (220401..220412).
  - Locks all 7 pre-registered blind predictors BEFORE editing and evaluates three editors on unseen test prompts:
      1. Iterative Fisher MLP-column Adam (`fisher_col`),
      2. Closed-form rank-K MEMIT (`memit_kv`),
      3. Closed-form rank-K null-space-projected AlphaEdit (`alphaedit_kv`).

Part E20-B (`--part e20b`, `--arch {subword_gpt|pythia410m}`):
  - 40 paired L/X worlds = 80 collision networks (24 pairs = 48 Subword-GPT networks 220601..220624
    + 16 pairs = 32 Pythia-410M networks 220701..220716).
  - Asymmetric 7-attribute world partitioning into a strongly coupled 4-attribute block B_A (0 swaps, high rho_A)
    and an orthogonal moderately coupled 3-attribute block B_B (partial swaps, moderate rho_B ~ 0.50),
    counterbalanced across L (B_A={0,1,2,5}, B_B={3,4,6}) and X (B_A={3,4,6,5}, B_B={0,1,2}) with fixed target
    masks P={0,1,2} and Q={3,4,6}.
  - Forces pairwise `within_cos` and 7x7 Schur-complement inverse Gram `C_unit(z)` into opposite-sign predictions!
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.masking_utils import create_causal_mask

import engine22 as e22
from e19_organic_real_facts import MODEL_SPECS, UnifiedCausalLMWrapper

HERE = Path(__file__).resolve().parent

E20A_DEV_SEEDS = [220201, 220202]
E20A_QWEN_MAIN_SEEDS = list(range(220301, 220337))   # 36 pairs = 72 models
E20A_LLAMA_MAIN_SEEDS = list(range(220401, 220413))  # 12 pairs = 24 models

E20B_DEV_SEEDS = [220501, 220502]
E20B_SUBWORD_MAIN_SEEDS = list(range(220601, 220625))  # 24 pairs = 48 models
E20B_PYTHIA_MAIN_SEEDS = list(range(220701, 220717))   # 16 pairs = 32 models

MASKS_SCHUR = {"P": (0, 1, 2), "Q": (3, 4, 6)}
EXPECTED_PYTHIA410M_SHA256 = "786bd9bcde112a970e1614807cbb23999482de65fc05c3e0795198719b5e1543"


def e20a_seed_to_mswap(model_key: str, phase: str, seed: int) -> int:
    if model_key == "llama31_8b":
        return 0
    if phase == "dev":
        return 0 if seed == 220201 else 4
    return 0 if (seed - 220301) < 24 else 4


# ---------------------------------------------------------------------------
# Part E20-A: Qwen3-4B (72 models) & Llama-3.1-8B (24 models) across 3 Editors
# ---------------------------------------------------------------------------
def verify_distinct_relation_first_tokens(tok) -> None:
    for noun, _short, (w0, w1) in e22.RELATIONS:
        id0 = tok.encode(" " + w0, add_special_tokens=False)[0]
        id1 = tok.encode(" " + w1, add_special_tokens=False)[0]
        assert id0 != id1, f"Relation {noun} binary words {w0!r}/{w1!r} share first token {id0}"


def install_world_causal_lm(
    wrapper: UnifiedCausalLMWrapper,
    stock_top: dict[str, torch.Tensor],
    table: np.ndarray,
    tr_enc: dict[str, Any],
    real_enc: dict[str, Any],
    real_ids: torch.Tensor,
    seed: int,
    steps: int = 336,
    lr: float = 1.15e-3,
) -> tuple[torch.Tensor, float]:
    dev = wrapper.device
    torch.manual_seed(seed * 10)
    with torch.no_grad():
        for name, param in wrapper.lm.named_parameters():
            if name in stock_top:
                param.copy_(stock_top[name].to(dev, non_blocking=True))
    wrapper.lm.requires_grad_(False)

    rank = 16
    adapters = []
    handles = []
    rng_t = torch.Generator(device="cpu").manual_seed(seed * 10 + 17)
    blks = wrapper.blocks()
    for l_idx in wrapper.active_layers:
        blk = blks[l_idx]
        for _mname, mod in blk.named_modules():
            if isinstance(mod, nn.Linear):
                out_f, in_f = mod.weight.shape
                a_p = (torch.randn((rank, in_f), generator=rng_t, dtype=torch.float32) * (1.0 / math.sqrt(in_f))).to(dev).requires_grad_(True)
                b_p = torch.zeros((out_f, rank), dtype=torch.float32, device=dev, requires_grad=True)
                adapters.append((mod, a_p, b_p))
                handles.append(
                    mod.register_forward_hook(
                        (lambda ap, bp: lambda _m, inp, out: out + ((inp[0].float() @ ap.T) @ bp.T).to(out.dtype))(a_p, b_p)
                    )
                )

    _, tr_words, _ = e22.build_split_examples(table, "train")
    tr_target_ids = e22.encode_word_ids(wrapper.tok, tr_words, dev, single_token_strict=False)
    params = [p for _, a_p, b_p in adapters for p in (a_p, b_p)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.04)
    n_tr = len(tr_words)
    n_real = len(e22.REAL_FACTS)
    n_epochs = max(1, steps // (n_tr // 64))
    total_steps = n_epochs * (n_tr // 64)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1.6e-4)
    np_rng = np.random.default_rng(seed * 10 + 99)

    losses = []
    try:
        for _ in range(n_epochs):
            perm = np_rng.permutation(n_tr)
            for b_start in range(0, n_tr, 64):
                idx = torch.as_tensor(perm[b_start : b_start + 64], dtype=torch.long, device=dev)
                r_idx = torch.as_tensor(np_rng.choice(n_real, size=12, replace=False), dtype=torch.long, device=dev)
                opt.zero_grad(set_to_none=True)
                lg_w = wrapper.forward_last_logits(tr_enc, idx, batch_size=64).float()
                loss_w = F.cross_entropy(lg_w, tr_target_ids[idx])
                losses.append(float(loss_w.detach().item()))
                lg_r = wrapper.forward_last_logits(real_enc, r_idx, batch_size=16).float()
                loss_r = F.cross_entropy(lg_r, real_ids[r_idx])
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
    return tr_target_ids, float(np.mean(losses[-7:]))


def compute_fisher_and_preedit_7x7(
    wrapper: UnifiedCausalLMWrapper,
    table: np.ndarray,
    tr_enc: dict[str, Any],
    tr_target_ids: torch.Tensor,
    structure: str,
    masks: dict[str, tuple[int, ...]] | None = None,
    known_P_cheaper_in_L: bool = True,
) -> tuple[torch.Tensor, dict[str, Any], list[np.ndarray], list[np.ndarray], np.ndarray]:
    dev = wrapper.device
    active_layers = wrapper.active_layers
    n_act = len(active_layers)
    down_weights = [wrapper.down_module(l).weight for l in active_layers]

    # 1. Empirical diagonal column Fisher across the 15 preserved neighbor republics (420 prompts)
    for w in down_weights:
        w.requires_grad_(True)
    fisher_cols = [torch.zeros(w.shape[1], dtype=torch.float64, device=dev) for w in down_weights]
    for e_id in range(1, 16):
        sub_idx = torch.arange(e_id * 28, (e_id + 1) * 28, dtype=torch.long, device=dev)
        wrapper.lm.zero_grad(set_to_none=True)
        lg_sub = wrapper.forward_last_logits(tr_enc, sub_idx, batch_size=32).float()
        F.cross_entropy(lg_sub, tr_target_ids[sub_idx]).backward()
        for l_i, w in enumerate(down_weights):
            fisher_cols[l_i] += w.grad.detach().float().double().pow(2).sum(dim=0) / 15.0
    for w in down_weights:
        w.requires_grad_(False)
    wrapper.lm.zero_grad(set_to_none=True)
    fisher_diag = torch.cat(fisher_cols, dim=0)
    f_tilde = fisher_diag + 0.01 * fisher_diag.mean() + 1e-18
    inv_sqrt_f = (1.0 / torch.sqrt(f_tilde)).view(n_act, -1)

    # 2. Pre-edit Soker et al. (2025) logit-lens & MLP associative keys across all 448 training prompts
    shift_all = table.copy()
    shift_all[0, :] ^= 1
    old_ids = e22.encode_word_ids(wrapper.tok, e22.build_split_examples(table, "train")[1][:28], dev, single_token_strict=False)
    opp_ids = e22.encode_word_ids(wrapper.tok, e22.build_split_examples(shift_all, "train")[1][:28], dev, single_token_strict=False)

    with torch.no_grad():
        idx28 = torch.arange(28, dtype=torch.long, device=dev)
        fnorm = wrapper.final_norm()
        head = wrapper.head_module()
        prenorm_holder = []
        pn_hook = fnorm.register_forward_pre_hook(lambda _m, inp: prenorm_holder.append(inp[0][:, -1, :].detach().float()))
        try:
            if wrapper.arch == "gpt_neox":
                out28 = wrapper.lm.gpt_neox(
                    input_ids=tr_enc["input_ids"][idx28],
                    attention_mask=tr_enc["attention_mask"][idx28],
                    use_cache=False,
                    output_hidden_states=True,
                    return_dict=True,
                )
            else:
                out28 = wrapper.lm.model(
                    input_ids=tr_enc["input_ids"][idx28],
                    attention_mask=tr_enc["attention_mask"][idx28],
                    use_cache=False,
                    output_hidden_states=True,
                    return_dict=True,
                )
        finally:
            pn_hook.remove()
        assert len(prenorm_holder) == 1
        h_prenorm28 = prenorm_holder[0]
        h_lens = fnorm(out28.hidden_states[wrapper.lens_layer][:, -1, :])
        h_fin = out28.last_hidden_state[:, -1, :]
        logits_lens = head(h_lens).float()
        logits_fin = head(h_fin).float()
        logp_lens = torch.log_softmax(logits_lens, dim=-1)
        logp_fin = torch.log_softmax(logits_fin, dim=-1)
        p_margins = logits_fin[torch.arange(28, device=dev), opp_ids] - logits_fin[torch.arange(28, device=dev), old_ids]

    base_kv_deltas = e22.compute_exact_prenorm_kv_deltas(
        fnorm=fnorm, head=head, h_prenorm=h_prenorm28, new_ids=opp_ids, old_ids=old_ids, n_active_layers=n_act
    )

    with torch.no_grad():

        key_chunks = [[] for _ in range(n_act)]
        for st in range(0, tr_enc["input_ids"].shape[0], 112):
            hooks = []
            b_keys = [None] * n_act
            for l_off, l_idx in enumerate(active_layers):
                mod = wrapper.down_module(l_idx)
                hooks.append(
                    mod.register_forward_hook(
                        (lambda lo: lambda _m, inp, _out: b_keys.__setitem__(lo, inp[0][:, -1, :].detach().float().cpu().numpy()))(l_off)
                    )
                )
            try:
                _ = wrapper.forward_last_logits(tr_enc, torch.arange(st, min(st + 112, tr_enc["input_ids"].shape[0]), device=dev), batch_size=112)
            finally:
                for h in hooks:
                    h.remove()
            for l_off in range(n_act):
                key_chunks[l_off].append(b_keys[l_off])
        keys_all = [np.concatenate(ch, axis=0) for ch in key_chunks]
        keys_edit = [ka[:28] for ka in keys_all]
        keys_pres = [ka[28:] for ka in keys_all]

    lens_lp, fin_lp, margins_tr = [], [], []
    for r in range(7):
        sl = slice(4 * r, 4 * (r + 1))
        idx4 = torch.arange(4 * r, 4 * (r + 1), device=dev)
        lens_lp.append(float(logp_lens[idx4, opp_ids[sl]].mean().item()))
        fin_lp.append(float(logp_fin[idx4, opp_ids[sl]].mean().item()))
        margins_tr.append(float(p_margins[sl].mean().item()))

    for w in down_weights:
        w.requires_grad_(True)
    w_grads_cpu = []
    for r in range(7):
        idx4 = torch.arange(4 * r, 4 * (r + 1), dtype=torch.long, device=dev)
        wrapper.lm.zero_grad(set_to_none=True)
        lg_r = wrapper.forward_last_logits(tr_enc, idx4, batch_size=8).float()
        m_r = (lg_r[torch.arange(4, device=dev), opp_ids[idx4]] - lg_r[torch.arange(4, device=dev), old_ids[idx4]]).mean()
        m_r.backward()
        parts_cpu = [
            (w.grad.detach().float() * inv_sqrt_f[l_o].float().unsqueeze(0)).reshape(-1).cpu()
            for l_o, w in enumerate(down_weights)
        ]
        w_grads_cpu.append(parts_cpu)
    for w in down_weights:
        w.requires_grad_(False)
    wrapper.lm.zero_grad(set_to_none=True)

    gram_raw = np.zeros((7, 7), dtype=np.float64)
    for l_o in range(n_act):
        mat_l = torch.stack([w_grads_cpu[r][l_o] for r in range(7)], dim=0).to(device=dev, dtype=torch.float64)
        gram_raw += (mat_l @ mat_l.T).cpu().numpy()
        del mat_l
    del w_grads_cpu

    pred_bundle = e22.score_blind_predictors_7x7(
        gram_raw=gram_raw,
        margins_train=margins_tr,
        final_flip_logp=fin_lp,
        lens_flip_logp=lens_lp,
        structure=structure,
        masks=masks,
        known_P_cheaper_in_L=known_P_cheaper_in_L,
    )
    h_u = np.asarray(pred_bundle["gram_unit"], dtype=np.float64)
    use_m = masks or e22.MASKS_3OF7
    coh_m, mix_m = ("P", "Q") if ((structure == "L") == known_P_cheaper_in_L) else ("Q", "P")
    c_idx, m_idx = use_m[coh_m], use_m[mix_m]
    within_pairs = [float(h_u[i, j]) for i in c_idx for j in c_idx if i < j]
    btw_pairs = [abs(float(h_u[i, j])) for i in c_idx for j in m_idx if i != j]
    pred_bundle["within_block_cos_mean"] = float(np.mean(within_pairs))
    pred_bundle["between_block_abs_cos_mean"] = float(np.mean(btw_pairs))
    pred_bundle["within_block_has_nonpositive"] = bool(min(within_pairs) <= 0.0)
    return fisher_diag, pred_bundle, keys_edit, keys_pres, base_kv_deltas


def run_three_editors_7x7(
    wrapper: UnifiedCausalLMWrapper,
    base_down_fp32: list[torch.Tensor],
    encs: dict[str, dict[str, Any]],
    table: np.ndarray,
    fisher_diag: torch.Tensor,
    keys_edit: list[np.ndarray],
    keys_pres: list[np.ndarray],
    base_kv_deltas: np.ndarray,
    axes_map: dict[str, tuple[int, ...]],
    seed: int,
    dev_base: torch.Tensor,
    dev_opp: torch.Tensor,
    dev_keep: torch.Tensor,
    test_base: torch.Tensor,
    test_opp: torch.Tensor,
    tkeep: torch.Tensor,
    valid: bool,
    test_target_prompts: list[str],
) -> dict[str, Any]:
    dev = wrapper.device
    active_layers = wrapper.active_layers
    n_act = len(active_layers)
    down_mods = [wrapper.down_module(l) for l in active_layers]
    down_params = [m.weight for m in down_mods]
    n_per_layer = base_down_fp32[0].shape[1]
    out_dim = base_down_fp32[0].shape[0]
    lr_col = float(wrapper.spec["lr_col"])
    f_tilde = fisher_diag + 0.01 * fisher_diag.mean() + 1e-18

    memit_qr = e22.precompute_memit_right_qr(keys_edit, keys_pres, dev)
    alpha_qr = e22.precompute_alphaedit_right_qr(keys_edit, keys_pres, dev)

    def eval_real_hits() -> int:
        preds = wrapper.forward_last_logits(encs["real"]).argmax(dim=-1).cpu().tolist()
        return sum(int(wrapper.tok.decode([pid]).strip().lower().startswith(ans.lower()[:4])) for pid, (_, ans) in zip(preds, e22.REAL_FACTS))

    def eval_free_gen(desired_84: list[str]) -> float:
        fw = wrapper.greedy_first_words(test_target_prompts, max_new_tokens=3)
        return float(sum(int(got == want.lower()) for got, want in zip(fw, desired_84)) / len(desired_84))

    def score_candidates_on_test(selected_by_name: dict[str, list[dict]]) -> dict[str, Any]:
        rows, ranks, ranks_rel, dev_sel = {}, {}, {}, {}
        for name, cands in selected_by_name.items():
            flip_axes = axes_map[name]
            des_tbl = table.copy()
            des_tbl[0, list(flip_axes)] ^= 1
            desired_84 = e22.build_split_examples(des_tbl, "test")[1][:84]
            first_dev_idx = next((i for i, c in enumerate(cands) if valid and e22.passed_edit_axes(c["dev"], flip_axes)), None)
            rows[name] = []
            for idx_k, cand in enumerate(cands):
                with torch.no_grad():
                    for l_o, bw in enumerate(base_down_fp32):
                        down_params[l_o].copy_(bw.to(torch.bfloat16))
                    if "_snap_cols" in cand:
                        for l_o, ct, upd in cand["_snap_cols"]:
                            down_params[l_o][:, ct] = upd
                    elif "_snap_full" in cand:
                        for l_o, upd in cand["_snap_full"].items():
                            down_params[l_o].copy_(upd)
                    pred = wrapper.forward_last_logits(encs["test"]).argmax(dim=-1)
                    ev, _ = e22.score_predictions_from_tokens(pred, test_base, test_opp, tkeep)
                    ev["real"] = eval_real_hits()
                    if idx_k == first_dev_idx or (first_dev_idx is None and idx_k == 0):
                        ev["free_gen_target_acc"] = eval_free_gen(desired_84)
                clean = {k: v for k, v in cand.items() if not k.startswith("_")}
                d_ok = e22.passed_edit_axes(cand["dev"], flip_axes)
                t_ok = e22.passed_edit_axes(ev, flip_axes)
                rows[name].append({
                    **clean,
                    "dev_pass": bool(valid and d_ok),
                    "rel_dev_and_test_pass": bool(d_ok and t_ok),
                    "test": ev,
                    "success": bool(valid and t_ok),
                })
            ranks[name] = next((i for i, q in enumerate(rows[name]) if q["success"]), len(e22.BUDGETS))
            ranks_rel[name] = next((i for i, q in enumerate(rows[name]) if q["rel_dev_and_test_pass"]), len(e22.BUDGETS))
            if first_dev_idx is not None:
                ch = rows[name][first_dev_idx]
                dev_sel[name] = {
                    "dev_found": True,
                    "selected_k": int(ch["budget_k"]),
                    "selected_rank_idx": int(first_dev_idx),
                    "test_success": bool(ch["success"]),
                    "l2": float(ch["l2"]),
                    "retention": float(e22.retained_frac(ch["test"])),
                    "free_gen_target_acc": float(ch["test"]["free_gen_target_acc"]),
                }
            else:
                dev_sel[name] = {
                    "dev_found": False,
                    "selected_k": None,
                    "selected_rank_idx": len(e22.BUDGETS),
                    "test_success": False,
                    "l2": None,
                    "retention": float(e22.retained_frac(rows[name][0]["test"])),
                    "free_gen_target_acc": float(rows[name][0]["test"]["free_gen_target_acc"]),
                }
        with torch.no_grad():
            for l_o, bw in enumerate(base_down_fp32):
                down_params[l_o].copy_(bw.to(torch.bfloat16))
        return {"edits": rows, "ranks": ranks, "ranks_relative": ranks_rel, "dev_selected": dev_sel}

    # 1) Fisher column editor
    fisher_sel = {}
    for kind, flip_axes in axes_map.items():
        des_tbl = table.copy()
        des_tbl[0, list(flip_axes)] ^= 1
        target = e22.encode_word_ids(wrapper.tok, e22.build_split_examples(des_tbl, "train")[1], dev, single_token_strict=False)
        rng = np.random.default_rng(510 + seed)
        ret = np.concatenate([rng.choice(28, size=3, replace=False) + 28 * ent for ent in range(1, 16)])
        ed_idx = torch.as_tensor(np.r_[np.arange(28), ret], dtype=torch.long, device=dev)
        ed_targets = target[ed_idx]
        weights = torch.empty(len(ed_idx), device=dev)
        weights[:28] = 0.5 / 28.0
        weights[28:] = 0.5 / float(len(ret))

        with torch.no_grad():
            for p, bw in zip(down_params, base_down_fp32):
                p.copy_(bw.to(torch.bfloat16))
        for p in down_params:
            p.requires_grad_(True)
        wrapper.lm.zero_grad(set_to_none=True)
        lg28 = wrapper.forward_last_logits(encs["train"], torch.arange(28, device=dev), batch_size=32).float()
        F.cross_entropy(lg28, target[:28]).backward()
        g_col = torch.cat([p.grad.detach().float().double().square().sum(0).sqrt() for p in down_params])
        for p in down_params:
            p.requires_grad_(False)
        wrapper.lm.zero_grad(set_to_none=True)
        order = np.argsort(-(g_col / torch.sqrt(f_tilde)).cpu().numpy(), kind="stable")

        def sort_k(c: dict):
            ev = c["dev"]
            accs = e22.group_acc_for_axes(ev, flip_axes)
            if e22.passed_edit_axes(ev, flip_axes):
                return (1, min(accs), sum(accs), -c["l2"], -c["step"])
            return (0, int(e22.retained_frac(ev) >= 0.98 - 1e-12), min(accs), sum(accs), -c["l2"], -c["step"])

        cands = []
        for b_k in e22.BUDGETS:
            with torch.no_grad():
                for p, bw in zip(down_params, base_down_fp32):
                    p.copy_(bw.to(torch.bfloat16))
            cols_by_l = [[] for _ in range(n_act)]
            for fi in order[:b_k]:
                cols_by_l[int(fi) // n_per_layer].append(int(fi) % n_per_layer)
            act_deltas, handles = [], []
            for l_o, cols in enumerate(cols_by_l):
                if cols:
                    ct = torch.tensor(cols, dtype=torch.long, device=dev)
                    dw = torch.zeros((out_dim, len(cols)), dtype=torch.float32, device=dev, requires_grad=True)
                    act_deltas.append((l_o, ct, dw))
                    handles.append(
                        down_mods[l_o].register_forward_hook(
                            (lambda ci, dp: lambda _m, inp, out: out + (inp[0][..., ci].float() @ dp.T).to(out.dtype))(ct, dw)
                        )
                    )
            opt = torch.optim.Adam([dw for _, _, dw in act_deltas], lr=lr_col)
            try:
                for step in range(1, max(e22.EDIT_STEPS) + 1):
                    opt.zero_grad(set_to_none=True)
                    lg_e = wrapper.forward_last_logits(encs["train"], ed_idx, batch_size=96).float()
                    (F.cross_entropy(lg_e, ed_targets, reduction="none") * weights).sum().backward()
                    opt.step()
                    if step in e22.EDIT_STEPS:
                        for h in handles:
                            h.remove()
                        handles.clear()
                        with torch.no_grad():
                            l2_sq, snaps = 0.0, []
                            for l_o, bw in enumerate(base_down_fp32):
                                down_params[l_o].copy_(bw.to(torch.bfloat16))
                            for l_o, ct, dw in act_deltas:
                                b_sub = base_down_fp32[l_o][:, ct]
                                upd = (b_sub + dw.detach()).to(torch.bfloat16)
                                down_params[l_o][:, ct] = upd
                                l2_sq += float((upd.float() - b_sub).double().pow(2).sum().item())
                                snaps.append((l_o, ct.detach().clone(), upd.detach().clone()))
                            dv_ev, _ = e22.score_predictions_from_tokens(
                                wrapper.forward_last_logits(encs["dev"]).argmax(dim=-1), dev_base, dev_opp, dev_keep
                            )
                            cands.append({"budget_k": int(b_k), "step": int(step), "l2": float(math.sqrt(l2_sq)), "dev": dv_ev, "_snap_cols": snaps})
                            for l_o, bw in enumerate(base_down_fp32):
                                down_params[l_o].copy_(bw.to(torch.bfloat16))
                        for l_o, ct, dw in act_deltas:
                            handles.append(
                                down_mods[l_o].register_forward_hook(
                                    (lambda ci, dp: lambda _m, inp, out: out + (inp[0][..., ci].float() @ dp.T).to(out.dtype))(ct, dw)
                                )
                            )
            finally:
                for h in handles:
                    h.remove()
        fisher_sel[kind] = [max((c for c in cands if c["budget_k"] == k), key=sort_k) for k in e22.BUDGETS]
    fisher_out = score_candidates_on_test(fisher_sel)

    # 2) & 3) Closed-form rank-K MEMIT and AlphaEdit
    kv_outs = {}
    for ed_key, qr_by_l in (("memit_kv", memit_qr), ("alphaedit_kv", alpha_qr)):
        kv_sel = {}
        for kind, flip_axes in axes_map.items():
            masked_deltas = np.zeros_like(base_kv_deltas)
            for r in flip_axes:
                masked_deltas[4 * r : 4 * (r + 1), :] = base_kv_deltas[4 * r : 4 * (r + 1), :]
            factors = e22.compute_kv_layer_factors_from_qr(qr_by_l, masked_deltas)
            pool = [(float(sv), l_o, r_i) for l_o, (_u, s_v, _vt) in enumerate(factors) for r_i, sv in enumerate(s_v) if sv > 1e-12]
            pool.sort(key=lambda t: (-t[0], t[1], t[2]))

            def sort_kv(c: dict):
                ev = c["dev"]
                accs = e22.group_acc_for_axes(ev, flip_axes)
                if e22.passed_edit_axes(ev, flip_axes):
                    return (1, min(accs), sum(accs), -c["l2"], -c["step"])
                return (0, int(e22.retained_frac(ev) >= 0.98 - 1e-12), min(accs), sum(accs), -c["l2"], -c["step"])

            cands = []
            for b_k in e22.BUDGETS:
                by_l = [[] for _ in range(n_act)]
                for _, l_o, r_i in pool[:b_k]:
                    by_l[l_o].append(r_i)
                n_layers_used = max(sum(1 for r_idx in by_l if r_idx), 1)
                layer_scale = float(n_act) / float(n_layers_used)
                unit_dw = {}
                for l_o, r_idx in enumerate(by_l):
                    if r_idx:
                        u_m, s_v, vt_m = factors[l_o]
                        dw_np = layer_scale * ((u_m[:, r_idx] * s_v[r_idx][None, :]) @ vt_m[r_idx, :])
                        unit_dw[l_o] = torch.from_numpy(dw_np.astype(np.float32)).to(dev)
                for g_i, alpha in enumerate(e22.KV_GAINS, 1):
                    with torch.no_grad():
                        l2_sq, snap_f = 0.0, {}
                        for l_o, bw in enumerate(base_down_fp32):
                            if l_o in unit_dw:
                                upd = (bw + float(alpha) * unit_dw[l_o]).to(torch.bfloat16)
                                down_params[l_o].copy_(upd)
                                l2_sq += float((upd.float() - bw).double().pow(2).sum().item())
                                snap_f[l_o] = upd.detach().clone()
                            else:
                                down_params[l_o].copy_(bw.to(torch.bfloat16))
                        dv_ev, _ = e22.score_predictions_from_tokens(
                            wrapper.forward_last_logits(encs["dev"]).argmax(dim=-1), dev_base, dev_opp, dev_keep
                        )
                        cands.append({"budget_k": int(b_k), "step": int(g_i), "gain_alpha": float(alpha), "l2": float(math.sqrt(l2_sq)), "dev": dv_ev, "_snap_full": snap_f})
            kv_sel[kind] = [max((c for c in cands if c["budget_k"] == k), key=sort_kv) for k in e22.BUDGETS]
        kv_outs[ed_key] = score_candidates_on_test(kv_sel)

    return {
        "fisher_col": fisher_out,
        "memit_kv": kv_outs["memit_kv"],
        "alphaedit_kv": kv_outs["alphaedit_kv"],
    }


def run_e20a(model_key: str, phase: str, out_dir: Path, lock_sha: str, shard: int = 0, num_shards: int = 1) -> None:
    dev = torch.device("cuda:0")
    wrapper = UnifiedCausalLMWrapper(model_key, dev)
    verify_distinct_relation_first_tokens(wrapper.tok)
    lr_install = 1.15e-3 if model_key == "qwen3_4b" else 9.5e-4

    prefix_tuple = tuple(f"model.layers.{i}." for i in wrapper.active_layers)
    stock_top = {
        k: p.detach().cpu().clone()
        for k, p in wrapper.lm.named_parameters()
        if k.startswith(prefix_tuple)
    }

    dummy = np.zeros((16, 7), dtype=np.int64)
    prompts = {sp: e22.build_split_examples(dummy, sp)[0] for sp in ("train", "dev", "test")}
    encs = {sp: wrapper.encode_and_cache(prompts[sp]) for sp in ("train", "dev", "test")}
    encs["real"] = wrapper.encode_and_cache([q for q, _ in e22.REAL_FACTS])
    real_ids = e22.encode_word_ids(wrapper.tok, [a for _, a in e22.REAL_FACTS], dev, single_token_strict=False)
    test_target_prompts = prompts["test"][:84]

    if phase == "dev":
        all_seeds = E20A_DEV_SEEDS[:1] if model_key == "llama31_8b" else E20A_DEV_SEEDS
    else:
        all_seeds = E20A_QWEN_MAIN_SEEDS if model_key == "qwen3_4b" else E20A_LLAMA_MAIN_SEEDS
    seeds = all_seeds[shard::num_shards]
    out_dir.mkdir(parents=True, exist_ok=True)

    def eval_pair(seed: int) -> dict[str, Any]:
        ms = e20a_seed_to_mswap(model_key, phase, seed)
        tbl_info = e22.build_graded_lx_tables(seed, m_swap=ms)
        models_out = []
        for st in ("L", "X"):
            table = tbl_info[st]
            tr_target_ids, final_loss = install_world_causal_lm(
                wrapper, stock_top, table, encs["train"], encs["real"], real_ids, seed, steps=336, lr=lr_install
            )
            shift = table.copy()
            shift[0, :] ^= 1
            dev_base = e22.encode_word_ids(wrapper.tok, e22.build_split_examples(table, "dev")[1], dev, single_token_strict=False)
            dev_opp = e22.encode_word_ids(wrapper.tok, e22.build_split_examples(shift, "dev")[1], dev, single_token_strict=False)
            dev_ev, dev_keep = e22.score_predictions_from_tokens(
                wrapper.forward_last_logits(encs["dev"]).argmax(dim=-1), dev_base, dev_opp, None
            )
            test_base = e22.encode_word_ids(wrapper.tok, e22.build_split_examples(table, "test")[1], dev, single_token_strict=False)
            test_opp = e22.encode_word_ids(wrapper.tok, e22.build_split_examples(shift, "test")[1], dev, single_token_strict=False)
            test_ev, tkeep = e22.score_predictions_from_tokens(
                wrapper.forward_last_logits(encs["test"]).argmax(dim=-1), test_base, test_opp, None
            )
            valid = bool(e22.base_admissible(dev_ev) and e22.base_admissible(test_ev))

            base_down_fp32 = [wrapper.down_module(l).weight.detach().float().clone() for l in wrapper.active_layers]
            fisher_diag, preedit, keys_edit, keys_pres, base_kv_deltas = compute_fisher_and_preedit_7x7(
                wrapper, table, encs["train"], tr_target_ids, st, masks=e22.MASKS_3OF7, known_P_cheaper_in_L=True
            )
            eds = run_three_editors_7x7(
                wrapper, base_down_fp32, encs, table, fisher_diag, keys_edit, keys_pres, base_kv_deltas,
                e22.MASKS_3OF7, seed, dev_base, dev_opp, dev_keep, test_base, test_opp, tkeep, valid, test_target_prompts
            )
            models_out.append({
                "seed": int(seed),
                "structure": st,
                "m_swap": int(ms),
                "base": {"dev": dev_ev, "test": test_ev, "valid": valid, "final_train_loss": final_loss},
                "preedit": preedit,
                "editors": eds,
            })
        return {
            "seed": int(seed),
            "model_key": model_key,
            "m_swap": int(ms),
            "table_within_corr": tbl_info["table_within_corr"],
            "models": models_out,
        }

    if phase == "dev" and shard == 0:
        aa_path = out_dir / f"e20a_{model_key}_aa.json"
        if not aa_path.exists():
            h1 = e22.canonical_hash(eval_pair(seeds[0]))
            h2 = e22.canonical_hash(eval_pair(seeds[0]))
            assert h1 == h2, f"E20-A A/A mismatch on {model_key}: {h1} != {h2}"
            e22.save_json(aa_path, {"passed": True, "model_key": model_key, "hashes": [h1, h2], "protocol_lock_sha256": lock_sha})
            e22.report_metric(**{f"e20a_{model_key}_aa_passed": 1})
            print(f"[E20-A A/A PASSED] {model_key} {h1}", flush=True)

    for seed in seeds:
        dst = out_dir / f"e20a_{model_key}_{phase}_{seed}.json"
        if dst.exists():
            continue
        t0 = time.monotonic()
        rec = eval_pair(seed)
        dt = round(time.monotonic() - t0, 2)
        rec["seconds"] = dt
        e22.save_json(dst, rec)
        m_l, m_x = rec["models"]
        b_f = 0.5 * ((m_l["editors"]["fisher_col"]["ranks"]["Q"] - m_l["editors"]["fisher_col"]["ranks"]["P"])
                     + (m_x["editors"]["fisher_col"]["ranks"]["P"] - m_x["editors"]["fisher_col"]["ranks"]["Q"]))
        b_a = 0.5 * ((m_l["editors"]["alphaedit_kv"]["ranks"]["Q"] - m_l["editors"]["alphaedit_kv"]["ranks"]["P"])
                     + (m_x["editors"]["alphaedit_kv"]["ranks"]["P"] - m_x["editors"]["alphaedit_kv"]["ranks"]["Q"]))
        e22.report_metric(seed=seed, m_swap=rec["m_swap"], fisher_B=b_f, alpha_B=b_a, seconds=dt)
        print(f"[E20-A {model_key} {phase}] seed={seed} swap={rec['m_swap']} fisher_B={b_f:+.2f} alpha_B={b_a:+.2f} ({dt}s)", flush=True)


# ---------------------------------------------------------------------------
# Part E20-B: Prospective Schur-Complement Collateral Collision Test (80 Models)
# ---------------------------------------------------------------------------
def build_schur_collision_tables(seed: int, n_entities: int, m_b_swaps: int) -> dict[str, Any]:
    """Construct symmetric L/X 7-attribute Schur-complement collision worlds with EXACT zero cross-block correlation:
      - In L: B_A = {0,1,2,5} has 0 swaps (table_rho_A = 1.00; editing P={0,1,2} leaves coupled sibling 5 fixed!),
              B_B = {3,4,6} has stratified within-a balanced swaps (editing Q={3,4,6} is a complete 3-of-3 block edit!).
      - In X: B_A = {3,4,6,5} has 0 swaps (editing Q={3,4,6} leaves coupled sibling 5 fixed!),
              B_B = {0,1,2} has the exact same stratified swaps (editing P={0,1,2} is the complete 3-of-3 block edit!).
      - Swaps are stratified within a=0 and a=1 separately so corr(B_A, B_B) == 0.0 identically for every seed!"""
    assert n_entities in (16, 32) and n_entities % 4 == 0
    rng = np.random.default_rng(seed)
    states = rng.permutation(np.arange(n_entities) % 4)
    a = (states % 2).astype(np.int64)
    b = (states // 2).astype(np.int64)
    x0, y0, z0 = rng.integers(0, 2, size=3)
    target_0 = np.array([x0, y0, 1 - y0, y0, 1 - y0, x0, z0], dtype=np.int64)

    b1 = b.copy()
    b2 = b.copy()
    srng = np.random.default_rng(seed + 910000 + 29 * m_b_swaps)
    if n_entities == 32:
        assert m_b_swaps == 4  # 2 swaps in a=0 + 2 swaps in a=1 => rho_B = 0.50, corr(a, b_k) = 0.0
        for arr in (b1, b2):
            for a_val in (0, 1):
                z_idx = np.where((np.arange(n_entities) > 0) & (a == a_val) & (arr == 0))[0]
                o_idx = np.where((np.arange(n_entities) > 0) & (a == a_val) & (arr == 1))[0]
                p0 = srng.choice(z_idx, size=2, replace=False)
                p1 = srng.choice(o_idx, size=2, replace=False)
                arr[p0] = 1
                arr[p1] = 0
    else:
        assert m_b_swaps == 1  # b1 swaps 1 pair in a=(1-a[0]), b2 swaps 1 pair in a=a[0] => rho_B = 2/3, corr(a, b_k) = 0.0
        a_opp = 1 - int(a[0])
        for arr, a_val in ((b1, a_opp), (b2, int(a[0]))):
            z_idx = np.where((np.arange(n_entities) > 0) & (a == a_val) & (arr == 0))[0]
            o_idx = np.where((np.arange(n_entities) > 0) & (a == a_val) & (arr == 1))[0]
            p0 = srng.choice(z_idx, size=1, replace=False)
            p1 = srng.choice(o_idx, size=1, replace=False)
            arr[p0] = 1
            arr[p1] = 0

    raw_l = np.column_stack([a, a, a, b, b1, a, b2]).astype(np.int64)
    raw_x = np.column_stack([b, b1, b2, a, a, a, a]).astype(np.int64)

    l_tbl = raw_l ^ raw_l[0] ^ target_0
    x_tbl = raw_x ^ raw_x[0] ^ target_0
    assert np.array_equal(l_tbl[0], x_tbl[0]) and np.array_equal(l_tbl[0], target_0)
    assert np.all(l_tbl.sum(axis=0) == n_entities // 2) and np.all(x_tbl.sum(axis=0) == n_entities // 2)

    fl_s = (1 - 2 * target_0).astype(np.float64)
    s_l = (2 * l_tbl.astype(np.float64) - 1.0) * fl_s[None, :]
    corr_l = (s_l.T @ s_l) / float(n_entities)
    rho_a = float((corr_l[0, 1] + corr_l[0, 2] + corr_l[1, 2] + corr_l[0, 5] + corr_l[1, 5] + corr_l[2, 5]) / 6.0)
    rho_b = float((corr_l[3, 4] + corr_l[3, 6] + corr_l[4, 6]) / 3.0)
    max_cross = max(abs(float(corr_l[i, j])) for i in (0, 1, 2, 5) for j in (3, 4, 6))
    assert abs(rho_a - 1.0) < 1e-12 and max_cross < 1e-12, f"Unexpected table corr: rho_A={rho_a}, max_cross={max_cross}"
    return {"L": l_tbl, "X": x_tbl, "table_rho_A": rho_a, "table_rho_B": rho_b}


class SubwordSchurNet(nn.Module):
    """Controlled 2-layer contextual residual MLP with token embeddings (no self-attention) over 32 entities x 7 attributes."""

    def __init__(self, vocab: int = 48, d_model: int = 64, d_ff: int = 192):
        super().__init__()
        self.tok = nn.Embedding(vocab, d_model)
        self.pos = nn.Parameter(torch.randn(4, d_model) * 0.02)
        self.ln1 = nn.LayerNorm(4 * d_model)
        self.fc1 = nn.Linear(4 * d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, d_ff)
        self.ff2 = nn.Linear(d_ff, d_model)
        self.head = nn.Linear(d_model, 2)

    def forward_with_ent0(self, x_seq: torch.Tensor, ent0_override: torch.Tensor | None = None) -> torch.Tensor:
        emb = self.tok(x_seq)
        if ent0_override is not None:
            is_e0 = (x_seq == 0).unsqueeze(-1).to(emb.dtype)
            if ent0_override.ndim == 1:
                emb = emb * (1.0 - is_e0) + is_e0 * ent0_override.view(1, 1, -1)
            else:
                emb = emb * (1.0 - is_e0) + is_e0 * ent0_override[:, None, None, :]
        h0 = emb + self.pos
        flat = h0.reshape(*h0.shape[:-2], -1)
        h1 = h0[..., 0, :] + self.fc2(F.gelu(self.fc1(self.ln1(flat))))
        h2 = h1 + self.ff2(F.gelu(self.ff1(self.ln2(h1))))
        return self.head(h2)


def run_e20b_subword(phase: str, out_dir: Path, lock_sha: str) -> None:
    dev = torch.device("cuda:0")
    seeds = E20B_DEV_SEEDS if phase == "dev" else E20B_SUBWORD_MAIN_SEEDS
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_steps = (10, 20, 32, 48, 64)

    def eval_subword_pair(seed: int) -> dict[str, Any]:
        tbls = build_schur_collision_tables(seed, n_entities=32, m_b_swaps=4)  # rho_A=1.00, rho_B=0.50
        rng_s = np.random.default_rng(seed + 4400)
        rels = 32 + rng_s.permutation(7)
        grid = np.indices((32, 7, 4, 4)).reshape(4, -1).T
        ent_i, rel_j, c_a, c_b = grid.T
        seq = np.stack([ent_i, rels[rel_j], 40 + c_a, 44 + c_b], axis=1).astype(np.int64)
        fold = (c_a + c_b) % 4
        splits = {
            "train": (seq[fold < 2], ent_i[fold < 2], rel_j[fold < 2]),
            "dev":   (seq[fold == 2], ent_i[fold == 2], rel_j[fold == 2]),
            "test":  (seq[fold == 3], ent_i[fold == 3], rel_j[fold == 3]),
        }

        models_out = []
        for st in ("L", "X"):
            table = tbls[st]
            st_off = 0 if st == "L" else 1
            torch.manual_seed(220000 + seed * 10 + st_off)
            model = SubwordSchurNet().to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
            tr_rng = np.random.default_rng(320000 + seed * 10 + st_off)
            x_tr = torch.from_numpy(splits["train"][0]).to(dev)
            y_tr = torch.from_numpy(table[splits["train"][1], splits["train"][2]]).long().to(dev)
            for _ in range(26):
                perm = torch.from_numpy(tr_rng.permutation(len(x_tr))).to(dev)
                for b_st in range(0, len(x_tr), 128):
                    idx = perm[b_st : b_st + 128]
                    opt.zero_grad(set_to_none=True)
                    F.cross_entropy(model.forward_with_ent0(x_tr[idx]), y_tr[idx]).backward()
                    opt.step()
            model.eval().requires_grad_(False)

            base_vec = model.tok.weight[0].detach().clone()
            y_e0 = table[0]
            seqs_0, rels_0, margins_sp, fin_lp_tr = {}, {}, {}, []
            for sp in ("train", "dev", "test"):
                xs, es, rs = splits[sp]
                x0 = torch.from_numpy(xs[es == 0]).to(dev)
                r0 = rs[es == 0]
                seqs_0[sp], rels_0[sp] = x0, r0
                with torch.no_grad():
                    lg0 = model.forward_with_ent0(x0, base_vec).float()
                    lp0 = torch.log_softmax(lg0, dim=-1)
                    mv = []
                    for j in range(7):
                        ob = int(y_e0[j])
                        sub = lg0[r0 == j]
                        mv.append(float((sub[:, 1 - ob] - sub[:, ob]).mean().item()))
                        if sp == "train":
                            fin_lp_tr.append(float(lp0[r0 == j, 1 - ob].mean().item()))
                    margins_sp[sp] = np.array(mv, dtype=np.float64)

            valid = bool(np.all(margins_sp["dev"] < -0.5) and np.all(margins_sp["test"] < -0.5))

            # Extract 7x7 flip-oriented Gram matrix wrt entity-0 representation
            m0_abs = np.maximum(np.abs(margins_sp["train"]), 1e-4)
            grads = []
            for j in range(7):
                v = base_vec.detach().clone().requires_grad_(True)
                ob = int(y_e0[j])
                sub = model.forward_with_ent0(seqs_0["train"][rels_0["train"] == j], v)
                (((sub[:, 1 - ob] - sub[:, ob]).mean()) / float(m0_abs[j])).backward()
                grads.append(v.grad.detach().double().cpu().numpy())
            j_mat = np.stack(grads, axis=0)  # [7, 64]
            gram_raw = j_mat @ j_mat.T
            preedit = e22.score_blind_predictors_7x7(
                gram_raw=gram_raw,
                margins_train=margins_sp["train"].tolist(),
                final_flip_logp=fin_lp_tr,
                lens_flip_logp=fin_lp_tr,
                structure=st,
                masks=MASKS_SCHUR,
                known_P_cheaper_in_L=False,  # Q={3,4,6} is complete 3-of-3 in L; P={0,1,2} is complete 3-of-3 in X!
            )

            # Evaluate discrete top-K coordinate Adam editor across K in {1,2,4,8,16,32} for P={0,1,2} and Q={3,4,6}
            # under strict zero-collateral preservation (all unflipped attributes including sibling 5 keep >=75% accuracy & <=0.15 norm shift!)
            old_t = torch.tensor([int(y_e0[j]) for j in range(7)], dtype=torch.long, device=dev)
            opp_t = 1 - old_t
            r_idx_t = {sp: torch.from_numpy(rels_0[sp]).long().to(dev) for sp in ("train", "dev", "test")}
            m0_t = {sp: torch.from_numpy(margins_sp[sp]).float().to(dev) for sp in ("train", "dev", "test")}
            m0_a_t = {sp: torch.clamp(m0_t[sp].abs(), min=1e-4) for sp in ("train", "dev", "test")}

            def eval_cands(c_vecs: torch.Tensor, sp: str) -> tuple[np.ndarray, np.ndarray]:
                x_rep = seqs_0[sp].unsqueeze(0).expand(c_vecs.shape[0], -1, -1)
                lg = model.forward_with_ent0(x_rep, ent0_override=c_vecs)
                preds = lg.argmax(dim=-1)
                deltas, opp_accs = [], []
                for j in range(7):
                    sub_l = lg[:, r_idx_t[sp] == j, :]
                    sub_p = preds[:, r_idx_t[sp] == j]
                    mj = (sub_l[:, :, opp_t[j]] - sub_l[:, :, old_t[j]]).mean(dim=1)
                    deltas.append((mj - m0_t[sp][j]) / m0_a_t[sp][j])
                    opp_accs.append((sub_p == opp_t[j]).float().mean(dim=1))
                return torch.stack(deltas, dim=1).cpu().numpy(), torch.stack(opp_accs, dim=1).cpu().numpy()

            jobs, sups, t_rows = [], [], []
            for m_name, t_idx in MASKS_SCHUR.items():
                # Use Gram-solved minimum-norm coordinate direction or sum-gradient coordinate ranking (standard blind top-K coordinate support)
                g_sum = j_mat[list(t_idx)].sum(axis=0)
                c_ord = np.argsort(-np.abs(g_sum), kind="stable")
                tm = [1.0 if j in t_idx else 0.0 for j in range(7)]
                for b_k in e22.BUDGETS:
                    sup = np.zeros(64, dtype=np.float32)
                    sup[c_ord[:b_k]] = 1.0
                    jobs.append((m_name, b_k))
                    sups.append(sup)
                    t_rows.append(tm)

            sup_t = torch.from_numpy(np.stack(sups, axis=0)).to(dev)
            targ_t = torch.tensor(t_rows, dtype=torch.float32, device=dev)
            pres_t = 1.0 - targ_t
            z_vecs = base_vec.unsqueeze(0).repeat(len(jobs), 1).detach().clone().requires_grad_(True)
            opt_e = torch.optim.Adam([z_vecs], lr=0.055)
            cands_by_job = [[] for _ in range(len(jobs))]

            for step in range(1, max(snap_steps) + 1):
                opt_e.zero_grad(set_to_none=True)
                x_rep = seqs_0["train"].unsqueeze(0).expand(len(jobs), -1, -1)
                lg_tr = model.forward_with_ent0(x_rep, ent0_override=z_vecs)
                d_tr_list = []
                for j in range(7):
                    sub_l = lg_tr[:, r_idx_t["train"] == j, :]
                    mj = (sub_l[:, :, opp_t[j]] - sub_l[:, :, old_t[j]]).mean(dim=1)
                    d_tr_list.append((mj - m0_t["train"][j]) / m0_a_t["train"][j])
                d_tr = torch.stack(d_tr_list, dim=1)
                loss_e = (
                    (F.relu(1.08 - d_tr) * targ_t).pow(2).sum(dim=1)
                    + 1.8 * (F.relu(d_tr - 0.05) * pres_t).pow(2).sum(dim=1)
                    + 1e-4 * (z_vecs - base_vec.unsqueeze(0)).pow(2).sum(dim=1)
                ).sum()
                loss_e.backward()
                with torch.no_grad():
                    z_vecs.grad.mul_(sup_t)
                opt_e.step()
                with torch.no_grad():
                    z_vecs.copy_(base_vec.unsqueeze(0) + (z_vecs - base_vec.unsqueeze(0)) * sup_t)
                if step in snap_steps:
                    with torch.no_grad():
                        d_dv, opp_dv = eval_cands(z_vecs, "dev")
                        l2_arr = (z_vecs - base_vec.unsqueeze(0)).norm(dim=1).cpu().numpy()
                        for j_i, (m_name, b_k) in enumerate(jobs):
                            f_ax = MASKS_SCHUR[m_name]
                            accs_dv = [float(opp_dv[j_i, a]) if a in f_ax else float(1.0 - opp_dv[j_i, a]) for a in range(7)]
                            pres_max_shift = max(float(d_dv[j_i, a]) for a in range(7) if a not in f_ax)
                            d_pass = bool(min(accs_dv) >= 0.75 - 1e-12 and pres_max_shift <= 0.15)
                            cands_by_job[j_i].append({
                                "budget_k": int(b_k),
                                "step": int(step),
                                "l2": float(l2_arr[j_i]),
                                "dev_pass": d_pass,
                                "dev_min_acc": float(min(accs_dv)),
                                "dev_pres_max_shift": pres_max_shift,
                                "_vec": z_vecs[j_i].detach().clone(),
                            })

            best_vecs = []
            best_meta = []
            for j_i, (m_name, b_k) in enumerate(jobs):
                best_c = max(
                    cands_by_job[j_i],
                    key=lambda c: (int(c["dev_pass"]), -c["l2"] if c["dev_pass"] else c["dev_min_acc"], -c["dev_pres_max_shift"]),
                )
                best_vecs.append(best_c.pop("_vec"))
                for c in cands_by_job[j_i]:
                    c.pop("_vec", None)
                best_meta.append((m_name, best_c))

            with torch.no_grad():
                d_te, opp_te = eval_cands(torch.stack(best_vecs, dim=0), "test")

            edits_out = {"P": [], "Q": []}
            for j_i, (m_name, best_c) in enumerate(best_meta):
                f_ax = MASKS_SCHUR[m_name]
                accs_te = [float(opp_te[j_i, a]) if a in f_ax else float(1.0 - opp_te[j_i, a]) for a in range(7)]
                pres_te = max(float(d_te[j_i, a]) for a in range(7) if a not in f_ax)
                t_pass = bool(valid and min(accs_te) >= 0.75 - 1e-12 and pres_te <= 0.15)
                edits_out[m_name].append({
                    **best_c,
                    "rel_dev_and_test_pass": bool(best_c["dev_pass"] and t_pass),
                    "test_min_acc": float(min(accs_te)),
                    "test_pres_max_shift": pres_te,
                    "success": t_pass,
                })

            ranks = {m_n: next((i for i, r in enumerate(edits_out[m_n]) if r["success"]), 6) for m_n in ("P", "Q")}
            dev_sel = {}
            for m_n in ("P", "Q"):
                fi = next((i for i, r in enumerate(edits_out[m_n]) if valid and r["dev_pass"]), None)
                ch = edits_out[m_n][fi] if fi is not None else edits_out[m_n][0]
                dev_sel[m_n] = {
                    "dev_found": fi is not None,
                    "selected_k": int(ch["budget_k"]) if fi is not None else None,
                    "selected_rank_idx": int(fi) if fi is not None else 6,
                    "test_success": bool(ch["success"]) if fi is not None else False,
                    "l2": float(ch["l2"]) if fi is not None else None,
                    "retention": 1.0,
                    "free_gen_target_acc": float(ch["test_min_acc"]),
                }
            models_out.append({
                "seed": int(seed),
                "structure": st,
                "m_swap": 4,
                "base": {"valid": valid},
                "preedit": preedit,
                "editors": {
                    "fisher_col": {
                        "edits": edits_out,
                        "ranks": ranks,
                        "dev_selected": dev_sel,
                    }
                },
            })
        return {"seed": int(seed), "arch": "subword_gpt", "m_swap": 4, "models": models_out}

    if phase == "dev":
        aa_path = out_dir / "e20b_subword_gpt_aa.json"
        if not aa_path.exists():
            h1 = e22.canonical_hash(eval_subword_pair(seeds[0]))
            h2 = e22.canonical_hash(eval_subword_pair(seeds[0]))
            assert h1 == h2, f"E20-B Subword A/A mismatch: {h1} != {h2}"
            e22.save_json(aa_path, {"passed": True, "arch": "subword_gpt", "hashes": [h1, h2], "protocol_lock_sha256": lock_sha})
            print(f"[E20-B Subword A/A PASSED] {h1}", flush=True)

    for seed in seeds:
        dst = out_dir / f"e20b_subword_gpt_{phase}_{seed}.json"
        if dst.exists():
            continue
        t0 = time.monotonic()
        rec = eval_subword_pair(seed)
        dt = round(time.monotonic() - t0, 2)
        rec["seconds"] = dt
        e22.save_json(dst, rec)
        m_l, m_x = rec["models"]
        dis = int(m_l["preedit"]["disagreements"]["C_unit_vs_within_cos"]) + int(m_x["preedit"]["disagreements"]["C_unit_vs_within_cos"])
        cmp_adv = 0.5 * (
            (m_l["editors"]["fisher_col"]["ranks"]["P"] - m_l["editors"]["fisher_col"]["ranks"]["Q"])
            + (m_x["editors"]["fisher_col"]["ranks"]["Q"] - m_x["editors"]["fisher_col"]["ranks"]["P"])
        )
        e22.report_metric(seed=seed, arch="subword_gpt", disagree_of_2=dis, schur_complete_adv=cmp_adv, seconds=dt)
        print(f"[E20-B subword_gpt {phase}] seed={seed} disagree={dis}/2 complete_vs_incomplete_B={cmp_adv:+.2f} ({dt}s)", flush=True)


def run_e20b_pythia410m(phase: str, out_dir: Path, lock_sha: str) -> None:
    dev = torch.device("cuda:0")
    default_dir = HERE.parent / "models" / "pythia-410m-step143000"
    model_dir = Path(os.environ.get("PYTHIA410M_DIR", str(default_dir)))
    bin_sha = e22.sha256_file(model_dir / "pytorch_model.bin")
    assert bin_sha == EXPECTED_PYTHIA410M_SHA256, f"Pythia-410M SHA256 mismatch: {bin_sha}"

    # Build a lightweight UnifiedCausalLMWrapper-compatible spec for Pythia-410M (24 layers, active 18..23)
    MODEL_SPECS["pythia410m"] = {
        "hf_id": "EleutherAI/pythia-410m",
        "env_var": "PYTHIA410M_DIR",
        "default_rel": "pythia-410m-step143000",
        "arch": "gpt_neox",
        "active_layers": range(18, 24),
        "lens_layer": 18,
        "lr_col": 0.022,
    }
    wrapper = UnifiedCausalLMWrapper("pythia410m", dev)
    verify_distinct_relation_first_tokens(wrapper.tok)
    prefix_tuple = tuple(f"gpt_neox.layers.{i}." for i in wrapper.active_layers)
    stock_top = {
        k: p.detach().cpu().clone()
        for k, p in wrapper.lm.named_parameters()
        if k.startswith(prefix_tuple)
    }

    dummy = np.zeros((16, 7), dtype=np.int64)
    prompts = {sp: e22.build_split_examples(dummy, sp)[0] for sp in ("train", "dev", "test")}
    encs = {sp: wrapper.encode_and_cache(prompts[sp]) for sp in ("train", "dev", "test")}
    encs["real"] = wrapper.encode_and_cache([q for q, _ in e22.REAL_FACTS])
    real_ids = e22.encode_word_ids(wrapper.tok, [a for _, a in e22.REAL_FACTS], dev, single_token_strict=False)
    test_target_prompts = prompts["test"][:84]

    ald_ids = wrapper.tok.encode(" Aldoria", add_special_tokens=False)
    assert len(ald_ids) >= 1
    subj_masks = {}
    for sp, n_e0 in (("train", 28), ("dev", 56), ("test", 84)):
        ids_mat = encs[sp]["input_ids"][:n_e0].cpu().tolist()
        m_np = np.zeros((n_e0, len(ids_mat[0])), dtype=bool)
        k_len = len(ald_ids)
        for r_i, row_toks in enumerate(ids_mat):
            found = False
            for pos_i in range(len(row_toks) - k_len + 1):
                if row_toks[pos_i : pos_i + k_len] == ald_ids:
                    m_np[r_i, pos_i : pos_i + k_len] = True
                    found = True
                    break
            assert found, f"Could not find Aldoria span {ald_ids} in {sp} row {r_i}: {row_toks}"
        subj_masks[sp] = torch.from_numpy(m_np).to(dev)

    d_hidden = int(encs["train"]["h_prefix"].shape[-1])
    snap_steps_py = (12, 24, 36, 48, 64)
    seeds = E20B_DEV_SEEDS if phase == "dev" else E20B_PYTHIA_MAIN_SEEDS
    out_dir.mkdir(parents=True, exist_ok=True)

    def forward_e0_with_delta(sp: str, delta_vec: torch.Tensor) -> torch.Tensor:
        n_e0 = subj_masks[sp].shape[0]
        hp_b = encs[sp]["h_prefix"][:n_e0]
        hp_mod = (hp_b.float() + subj_masks[sp].unsqueeze(-1).float() * delta_vec.view(1, 1, -1)).to(hp_b.dtype)
        sub_bundle = {
            "input_ids": encs[sp]["input_ids"][:n_e0],
            "attention_mask": encs[sp]["attention_mask"][:n_e0],
            "h_prefix": hp_mod,
        }
        return wrapper.forward_last_logits(sub_bundle, batch_size=96).float()

    def eval_pythia_pair(seed: int) -> dict[str, Any]:
        tbls = build_schur_collision_tables(seed, n_entities=16, m_b_swaps=1)  # rho_A=1.00, rho_B=0.667, cross=0.000
        models_out = []
        for st in ("L", "X"):
            table = tbls[st]
            _tr_target_ids, final_loss = install_world_causal_lm(
                wrapper, stock_top, table, encs["train"], encs["real"], real_ids, seed, steps=448, lr=1.35e-3
            )
            shift = table.copy()
            shift[0, :] ^= 1
            tr_old = e22.encode_word_ids(wrapper.tok, e22.build_split_examples(table, "train")[1][:28], dev, single_token_strict=False)
            tr_opp = e22.encode_word_ids(wrapper.tok, e22.build_split_examples(shift, "train")[1][:28], dev, single_token_strict=False)
            dev_base = e22.encode_word_ids(wrapper.tok, e22.build_split_examples(table, "dev")[1], dev, single_token_strict=False)
            dev_opp = e22.encode_word_ids(wrapper.tok, e22.build_split_examples(shift, "dev")[1], dev, single_token_strict=False)
            base_dv_preds = wrapper.forward_last_logits(encs["dev"]).argmax(dim=-1)
            dev_ev, dev_keep = e22.score_predictions_from_tokens(base_dv_preds, dev_base, dev_opp, None)

            test_base = e22.encode_word_ids(wrapper.tok, e22.build_split_examples(table, "test")[1], dev, single_token_strict=False)
            test_opp = e22.encode_word_ids(wrapper.tok, e22.build_split_examples(shift, "test")[1], dev, single_token_strict=False)
            base_te_preds = wrapper.forward_last_logits(encs["test"]).argmax(dim=-1)
            test_ev, tkeep = e22.score_predictions_from_tokens(base_te_preds, test_base, test_opp, None)
            valid = bool(e22.base_admissible(dev_ev) and e22.base_admissible(test_ev))

            # Pre-edit 7x7 subject-bottleneck Gram matrix H_subj & Soker et al. (2025) logit-lens features
            with torch.no_grad():
                idx28 = torch.arange(28, dtype=torch.long, device=dev)
                out28 = wrapper.lm.gpt_neox(
                    input_ids=encs["train"]["input_ids"][idx28],
                    attention_mask=encs["train"]["attention_mask"][idx28],
                    use_cache=False,
                    output_hidden_states=True,
                    return_dict=True,
                )
                fnorm = wrapper.final_norm()
                head = wrapper.head_module()
                logp_lens = torch.log_softmax(head(fnorm(out28.hidden_states[wrapper.lens_layer][:, -1, :])).float(), dim=-1)
                lg_fin0 = head(out28.last_hidden_state[:, -1, :]).float()
                logp_fin = torch.log_softmax(lg_fin0, dim=-1)
                p_m0 = lg_fin0[idx28, tr_opp] - lg_fin0[idx28, tr_old]

            margins_tr, fin_lp, lens_lp = [], [], []
            for r in range(7):
                sl = slice(4 * r, 4 * (r + 1))
                i4 = torch.arange(4 * r, 4 * (r + 1), device=dev)
                margins_tr.append(float(p_m0[sl].mean().item()))
                fin_lp.append(float(logp_fin[i4, tr_opp[sl]].mean().item()))
                lens_lp.append(float(logp_lens[i4, tr_opp[sl]].mean().item()))

            m0_abs = [max(abs(m), 1e-3) for m in margins_tr]
            grads_7 = []
            for r in range(7):
                d_var = torch.zeros(d_hidden, dtype=torch.float32, device=dev, requires_grad=True)
                lg_e0 = forward_e0_with_delta("train", d_var)
                i4 = torch.arange(4 * r, 4 * (r + 1), device=dev)
                norm_m = ((lg_e0[i4, tr_opp[i4]] - lg_e0[i4, tr_old[i4]]).mean()) / float(m0_abs[r])
                norm_m.backward()
                grads_7.append(d_var.grad.detach().double().cpu().numpy())
            j_mat = np.stack(grads_7, axis=0)  # [7, 1024]
            preedit = e22.score_blind_predictors_7x7(
                gram_raw=(j_mat @ j_mat.T),
                margins_train=margins_tr,
                final_flip_logp=fin_lp,
                lens_flip_logp=lens_lp,
                structure=st,
                masks=MASKS_SCHUR,
                known_P_cheaper_in_L=False,
            )

            # Discrete top-K subject-coordinate Adam editor across K in {1,2,4,8,16,32} for P={0,1,2} and Q={3,4,6}
            edits_out, ranks, dev_sel = {}, {}, {}
            for m_name, f_ax in MASKS_SCHUR.items():
                des_tbl = table.copy()
                des_tbl[0, list(f_ax)] ^= 1
                t_e0_tr = e22.encode_word_ids(wrapper.tok, e22.build_split_examples(des_tbl, "train")[1][:28], dev, single_token_strict=False)
                g_init = j_mat[list(f_ax)].sum(axis=0)
                coord_ord = np.argsort(-np.abs(g_init), kind="stable")

                def sort_py(c: dict):
                    ev = c["dev"]
                    accs = e22.group_acc_for_axes(ev, f_ax)
                    if e22.passed_edit_axes(ev, f_ax):
                        return (1, min(accs), sum(accs), -c["l2"], -c["step"])
                    return (0, min(accs), sum(accs), -c["l2"], -c["step"])

                cands_m = []
                for b_k in e22.BUDGETS:
                    sup = torch.zeros(d_hidden, dtype=torch.float32, device=dev)
                    sup[torch.as_tensor(coord_ord[:b_k], dtype=torch.long, device=dev)] = 1.0
                    d_vec = torch.zeros(d_hidden, dtype=torch.float32, device=dev, requires_grad=True)
                    opt_d = torch.optim.Adam([d_vec], lr=0.14)
                    for step in range(1, max(snap_steps_py) + 1):
                        opt_d.zero_grad(set_to_none=True)
                        lg_tr = forward_e0_with_delta("train", d_vec * sup)
                        # Weighted CE: flipped attributes + preserved attributes (including sibling 5!)
                        per_ex = F.cross_entropy(lg_tr, t_e0_tr, reduction="none")
                        loss_d = per_ex.mean() + 1e-4 * (d_vec * sup).pow(2).sum()
                        loss_d.backward()
                        with torch.no_grad():
                            d_vec.grad.mul_(sup)
                        opt_d.step()
                        if step in snap_steps_py:
                            with torch.no_grad():
                                eff_d = (d_vec * sup).detach().clone()
                                dv_p_all = base_dv_preds.clone()
                                dv_p_all[:56] = forward_e0_with_delta("dev", eff_d).argmax(dim=-1)
                                dv_ev_k, _ = e22.score_predictions_from_tokens(dv_p_all, dev_base, dev_opp, dev_keep)
                                cands_m.append({
                                    "budget_k": int(b_k),
                                    "step": int(step),
                                    "l2": float(eff_d.norm().item()),
                                    "dev": dv_ev_k,
                                    "_vec": eff_d,
                                })

                best_by_k = [max((c for c in cands_m if c["budget_k"] == k), key=sort_py) for k in e22.BUDGETS]
                rows_m = []
                for cand in best_by_k:
                    eff_d = cand.pop("_vec")
                    with torch.no_grad():
                        te_p_all = base_te_preds.clone()
                        te_p_all[:84] = forward_e0_with_delta("test", eff_d).argmax(dim=-1)
                        te_ev_k, _ = e22.score_predictions_from_tokens(te_p_all, test_base, test_opp, tkeep)
                        t_accs = e22.group_acc_for_axes(te_ev_k, f_ax)
                        te_ev_k["free_gen_target_acc"] = float(np.mean(t_accs))
                    d_ok = e22.passed_edit_axes(cand["dev"], f_ax)
                    t_ok = e22.passed_edit_axes(te_ev_k, f_ax)
                    rows_m.append({
                        **cand,
                        "dev_pass": bool(valid and d_ok),
                        "rel_dev_and_test_pass": bool(d_ok and t_ok),
                        "test": te_ev_k,
                        "success": bool(valid and t_ok),
                    })
                for c in cands_m:
                    c.pop("_vec", None)
                edits_out[m_name] = rows_m
                ranks[m_name] = next((i for i, r in enumerate(rows_m) if r["success"]), 6)
                fi = next((i for i, r in enumerate(rows_m) if r["dev_pass"]), None)
                ch = rows_m[fi] if fi is not None else rows_m[0]
                dev_sel[m_name] = {
                    "dev_found": fi is not None,
                    "selected_k": int(ch["budget_k"]) if fi is not None else None,
                    "selected_rank_idx": int(fi) if fi is not None else 6,
                    "test_success": bool(ch["success"]) if fi is not None else False,
                    "l2": float(ch["l2"]) if fi is not None else None,
                    "retention": float(e22.retained_frac(ch["test"])),
                    "free_gen_target_acc": float(ch["test"]["free_gen_target_acc"]),
                }

            models_out.append({
                "seed": int(seed),
                "structure": st,
                "m_swap": 1,
                "base": {"dev": dev_ev, "test": test_ev, "valid": valid, "final_train_loss": final_loss},
                "preedit": preedit,
                "editors": {"fisher_col": {"edits": edits_out, "ranks": ranks, "dev_selected": dev_sel}},
            })
        return {"seed": int(seed), "arch": "pythia410m", "m_swap": 1, "models": models_out}

    if phase == "dev":
        aa_path = out_dir / "e20b_pythia410m_aa.json"
        if not aa_path.exists():
            h1 = e22.canonical_hash(eval_pythia_pair(seeds[0]))
            h2 = e22.canonical_hash(eval_pythia_pair(seeds[0]))
            assert h1 == h2, f"E20-B Pythia-410M A/A mismatch: {h1} != {h2}"
            e22.save_json(aa_path, {"passed": True, "arch": "pythia410m", "hashes": [h1, h2], "protocol_lock_sha256": lock_sha})
            print(f"[E20-B Pythia-410M A/A PASSED] {h1}", flush=True)

    for seed in seeds:
        dst = out_dir / f"e20b_pythia410m_{phase}_{seed}.json"
        if dst.exists():
            continue
        t0 = time.monotonic()
        rec = eval_pythia_pair(seed)
        dt = round(time.monotonic() - t0, 2)
        rec["seconds"] = dt
        e22.save_json(dst, rec)
        m_l, m_x = rec["models"]
        dis = int(m_l["preedit"]["disagreements"]["C_unit_vs_within_cos"]) + int(m_x["preedit"]["disagreements"]["C_unit_vs_within_cos"])
        cmp_adv = 0.5 * (
            (m_l["editors"]["fisher_col"]["ranks"]["P"] - m_l["editors"]["fisher_col"]["ranks"]["Q"])
            + (m_x["editors"]["fisher_col"]["ranks"]["Q"] - m_x["editors"]["fisher_col"]["ranks"]["P"])
        )
        e22.report_metric(seed=seed, arch="pythia410m", disagree_of_2=dis, schur_complete_adv=cmp_adv, seconds=dt)
        print(f"[E20-B pythia410m {phase}] seed={seed} disagree={dis}/2 complete_vs_incomplete_B={cmp_adv:+.2f} ({dt}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("e20a", "e20b"), required=True)
    ap.add_argument("--model", choices=("qwen3_4b", "llama31_8b"), default="qwen3_4b")
    ap.add_argument("--arch", choices=("subword_gpt", "pythia410m"), default="subword_gpt")
    ap.add_argument("--phase", choices=("dev", "main"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()

    lock_sha = e22.verify_protocol_lock(HERE)
    e22.configure_determinism(strict=True)
    e22.verify_exclusive_gpus()

    if args.part == "e20a":
        run_e20a(args.model, args.phase, args.out, lock_sha, shard=args.shard, num_shards=args.num_shards)
    elif args.arch == "subword_gpt":
        run_e20b_subword(args.phase, args.out, lock_sha)
    else:
        run_e20b_pythia410m(args.phase, args.out, lock_sha)


if __name__ == "__main__":
    main()
