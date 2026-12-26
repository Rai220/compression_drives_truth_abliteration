"""E24 (Series P23): Separating Within-Group Coupling from Combinatorial Profile Familiarity
on Qwen/Qwen3-4B-Instruct-2507 and meta-llama/Llama-3.1-8B Across Three Editors (Fisher, MEMIT, AlphaEdit).

Part E24-A (`--part e24a`, `--model {qwen3_4b|llama31_8b}`):
  - Evaluates locked 16x7 binary L/X world pairs from `tables_p23.json` where EVERY table has 16 unique rows,
    exact 8 ones / 8 zeros per column, exact 0.000000 correlation across ALL 15 off-block attribute pairs,
    and BOTH target profiles p_coh and p_mix are genuinely unseen (0 neighbor copies, exact min Hamming distance 1,
    and exact 1 neighbor at Hamming distance 1):
      * Qwen3-4B: 36 L/X pairs = 72 models across within-group rho_bit in {0.00, 0.25, 0.50} (12 pairs per tier).
      * Llama-3.1-8B: 24 L/X pairs = 48 models across extreme tiers rho_bit in {0.00, 0.50} (12 pairs per tier).

Part E24-B (`--part e24b`, `--model qwen3_4b`):
  - Evaluates the 36 new L/X pairs (72 models) of the 2x2 combinatorial profile-presence factorial
    (pres_coh, pres_mix) in {(1,0), (0,1), (1,1)} across fixed pairwise correlation rho_bit in {0.00, 0.25}
    (6 non-permutation-equivalent pairs per cell, combining with the 12 (0,0) pairs from E24-A for a full 48-pair = 96-model
    balanced 2x2x2 factorial).
  - Records empirical pre-edit gradient cosines under three Fisher preconditioners (entity_grouped, per_example, unwhitened)
    separately from rho_bit, locks all 8 blind predictors BEFORE editing, and evaluates fisher_col, memit_kv, and alphaedit_kv
    across K in {1, 2, 4, 8, 16, 32} on both K=1 and dev->test primary endpoints.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import engine23 as e23

HERE = Path(__file__).resolve().parent


def verify_distinct_relation_first_tokens(tok) -> None:
    for noun, _short, (w0, w1) in e23.RELATIONS:
        id0 = tok.encode(" " + w0, add_special_tokens=False)[0]
        id1 = tok.encode(" " + w1, add_special_tokens=False)[0]
        assert id0 != id1, f"Relation {noun} binary words {w0!r}/{w1!r} share first token {id0}"


def install_world_causal_lm(
    wrapper: e23.UnifiedCausalLMWrapper,
    stock_top: dict[str, torch.Tensor],
    table: np.ndarray,
    tr_enc: dict[str, Any],
    real_enc: dict[str, Any],
    real_ids: torch.Tensor,
    seed: int,
    steps: int = 336,
    lr: float = 1.15e-3,
) -> tuple[torch.Tensor, float]:
    """Install 16x7 world via 336 steps x batch 64 (48 passes over 448 train prompts) into active upper blocks."""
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

    _, tr_words, _ = e23.build_split_examples(table, "train")
    tr_target_ids = e23.encode_word_ids(wrapper.tok, tr_words, dev, single_token_strict=False)
    params = [p for _, a_p, b_p in adapters for p in (a_p, b_p)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.04)
    n_tr = len(tr_words)
    n_real = len(e23.REAL_FACTS)
    n_passes = max(1, steps // (n_tr // 64))
    total_steps = n_passes * (n_tr // 64)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1.6e-4)
    np_rng = np.random.default_rng(seed * 10 + 99)

    losses = []
    try:
        for _ in range(n_passes):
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


def compute_fisher_variants_and_preedit_7x7(
    wrapper: e23.UnifiedCausalLMWrapper,
    table: np.ndarray,
    tr_enc: dict[str, Any],
    tr_target_ids: torch.Tensor,
    structure: str,
) -> tuple[torch.Tensor, dict[str, Any], list[np.ndarray], list[np.ndarray], np.ndarray]:
    """Extract empirical column Fisher (comparing entity-grouped vs. per-example vs. unwhitened geometry per Kunstner et al. 2019),
    all 8 blind predictors, and MLP associative keys BEFORE editing."""
    dev = wrapper.device
    active_layers = wrapper.active_layers
    n_act = len(active_layers)
    down_mods = [wrapper.down_module(l) for l in active_layers]
    down_weights = [m.weight for m in down_mods]

    # 1a. Entity-grouped empirical column Fisher (15 neighbor republics x 28 prompts = 420 prompts)
    # 1b. Per-example empirical column Fisher: exact sum_{i} ||g_i[:, c]||_2^2 via Rank-1 forward/backward hook!
    per_ex_cols = [torch.zeros(w.shape[1], dtype=torch.float64, device=dev) for w in down_weights]
    fisher_cols = [torch.zeros(w.shape[1], dtype=torch.float64, device=dev) for w in down_weights]
    for w in down_weights:
        w.requires_grad_(True)

    for e_id in range(1, 16):
        sub_idx = torch.arange(e_id * 28, (e_id + 1) * 28, dtype=torch.long, device=dev)
        act_in = [None] * n_act
        grad_out = [None] * n_act
        h_hooks = []
        for l_o, mod in enumerate(down_mods):
            h_hooks.append(mod.register_forward_hook((lambda lo: lambda _m, inp, _o: act_in.__setitem__(lo, inp[0][:, -1, :].detach().float()))(l_o)))
            h_hooks.append(mod.register_full_backward_hook((lambda lo: lambda _m, _gi, go: grad_out.__setitem__(lo, go[0][:, -1, :].detach().float()))(l_o)))
        try:
            wrapper.lm.zero_grad(set_to_none=True)
            lg_sub = wrapper.forward_last_logits(tr_enc, sub_idx, batch_size=32).float()
            F.cross_entropy(lg_sub, tr_target_ids[sub_idx]).backward()
        finally:
            for hh in h_hooks:
                hh.remove()
        for l_i, w in enumerate(down_weights):
            # Grouped Fisher: squared batch-mean gradient across entity e_id's 28 prompts
            fisher_cols[l_i] += w.grad.detach().float().double().pow(2).sum(dim=0) / 15.0
            # Per-example Fisher: for linear y = x W^T, per-example d(loss_n)/dW[:, c] = (28 * go_n) * x_n[c], so ||g_n[:, c]||_2^2 = ||28*go_n||_2^2 * x_n[c]^2!
            go_norm_sq = (28.0 * grad_out[l_i]).double().pow(2).sum(dim=1)  # [28]
            x_sq = act_in[l_i].double().pow(2)  # [28, d_ff]
            per_ex_cols[l_i] += (go_norm_sq.unsqueeze(1) * x_sq).mean(dim=0) / 15.0

    for w in down_weights:
        w.requires_grad_(False)
    wrapper.lm.zero_grad(set_to_none=True)

    fisher_grouped = torch.cat(fisher_cols, dim=0)
    fisher_per_ex = torch.cat(per_ex_cols, dim=0)
    f_tilde_grp = fisher_grouped + 0.01 * fisher_grouped.mean() + 1e-18
    f_tilde_pex = fisher_per_ex + 0.01 * fisher_per_ex.mean() + 1e-18
    inv_sqrt_grp = (1.0 / torch.sqrt(f_tilde_grp)).view(n_act, -1)
    inv_sqrt_pex = (1.0 / torch.sqrt(f_tilde_pex)).view(n_act, -1)

    # 2. Pre-edit Soker et al. (2025) logit-lens & associative keys
    shift_all = table.copy()
    shift_all[0, :] ^= 1
    old_ids = e23.encode_word_ids(wrapper.tok, e23.build_split_examples(table, "train")[1][:28], dev)
    opp_ids = e23.encode_word_ids(wrapper.tok, e23.build_split_examples(shift_all, "train")[1][:28], dev)

    with torch.no_grad():
        idx28 = torch.arange(28, dtype=torch.long, device=dev)
        fnorm = wrapper.final_norm()
        head = wrapper.head_module()
        prenorm_holder = []
        pn_hook = fnorm.register_forward_pre_hook(lambda _m, inp: prenorm_holder.append(inp[0][:, -1, :].detach().float()))
        try:
            out28 = wrapper.lm.model(
                input_ids=tr_enc["input_ids"][idx28],
                attention_mask=tr_enc["attention_mask"][idx28],
                use_cache=False,
                output_hidden_states=True,
                return_dict=True,
            )
        finally:
            pn_hook.remove()
        h_prenorm28 = prenorm_holder[0]
        logits_lens = head(fnorm(out28.hidden_states[wrapper.lens_layer][:, -1, :])).float()
        logits_fin = head(out28.last_hidden_state[:, -1, :]).float()
        logp_lens = torch.log_softmax(logits_lens, dim=-1)
        logp_fin = torch.log_softmax(logits_fin, dim=-1)
        p_margins = logits_fin[torch.arange(28, device=dev), opp_ids] - logits_fin[torch.arange(28, device=dev), old_ids]

    base_kv_deltas = e23.compute_exact_prenorm_kv_deltas(
        fnorm=fnorm, head=head, h_prenorm=h_prenorm28, new_ids=opp_ids, old_ids=old_ids, n_active_layers=n_act
    )

    with torch.no_grad():
        key_chunks = [[] for _ in range(n_act)]
        for st in range(0, tr_enc["input_ids"].shape[0], 112):
            hooks = []
            b_keys = [None] * n_act
            for l_off, l_idx in enumerate(active_layers):
                mod = down_mods[l_off]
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
    grads_grp_cpu, grads_pex_cpu, grads_unw_cpu = [], [], []
    for r in range(7):
        idx4 = torch.arange(4 * r, 4 * (r + 1), dtype=torch.long, device=dev)
        wrapper.lm.zero_grad(set_to_none=True)
        lg_r = wrapper.forward_last_logits(tr_enc, idx4, batch_size=8).float()
        (lg_r[torch.arange(4, device=dev), opp_ids[idx4]] - lg_r[torch.arange(4, device=dev), old_ids[idx4]]).mean().backward()
        p_g, p_e, p_u = [], [], []
        for l_o, w in enumerate(down_weights):
            gf = w.grad.detach().float()
            p_g.append((gf * inv_sqrt_grp[l_o].float().unsqueeze(0)).reshape(-1).cpu())
            p_e.append((gf * inv_sqrt_pex[l_o].float().unsqueeze(0)).reshape(-1).cpu())
            p_u.append(gf.reshape(-1).cpu())
        grads_grp_cpu.append(p_g)
        grads_pex_cpu.append(p_e)
        grads_unw_cpu.append(p_u)
    for w in down_weights:
        w.requires_grad_(False)
    wrapper.lm.zero_grad(set_to_none=True)

    def build_gram(g_cpu) -> np.ndarray:
        gr = np.zeros((7, 7), dtype=np.float64)
        for l_o in range(n_act):
            mat_l = torch.stack([g_cpu[r][l_o] for r in range(7)], dim=0).to(device=dev, dtype=torch.float64)
            gr += (mat_l @ mat_l.T).cpu().numpy()
            del mat_l
        return gr

    gram_grp = build_gram(grads_grp_cpu)
    gram_pex = build_gram(grads_pex_cpu)
    gram_unw = build_gram(grads_unw_cpu)
    del grads_grp_cpu, grads_pex_cpu, grads_unw_cpu

    pred_bundle = e23.score_blind_predictors_7x7(
        gram_raw=gram_grp,
        margins_train=margins_tr,
        final_flip_logp=fin_lp,
        lens_flip_logp=lens_lp,
        structure=structure,
        masks=e23.MASKS_3OF7,
        known_P_cheaper_in_L=True,
    )
    coh_m, mix_m = ("P", "Q") if structure == "L" else ("Q", "P")
    c_idx, m_idx = e23.MASKS_3OF7[coh_m], e23.MASKS_3OF7[mix_m]

    def cos_stats(gr_raw: np.ndarray) -> dict[str, float]:
        d = np.diag(gr_raw)
        inv = 1.0 / np.sqrt(np.maximum(d, 1e-18))
        hu = gr_raw * np.outer(inv, inv)
        np.fill_diagonal(hu, 1.0)
        c_w = [float(hu[i, j]) for i in c_idx for j in c_idx if i < j]
        m_w = [float(hu[i, j]) for i in m_idx for j in m_idx if i < j]
        return {
            "coh_within_cos_mean": float(np.mean(c_w)),
            "mix_within_cos_mean": float(np.mean(m_w)),
            "coh_minus_mix_cos": float(np.mean(c_w) - np.mean(m_w)),
        }

    pred_bundle["geometry_variants"] = {
        "entity_grouped_fisher": cos_stats(gram_grp),
        "per_example_fisher": cos_stats(gram_pex),
        "unwhitened_raw": cos_stats(gram_unw),
    }
    pred_bundle["within_block_cos_mean"] = pred_bundle["geometry_variants"]["entity_grouped_fisher"]["coh_within_cos_mean"]
    pred_bundle["mixed_triple_cos_mean"] = pred_bundle["geometry_variants"]["entity_grouped_fisher"]["mix_within_cos_mean"]
    return fisher_grouped, pred_bundle, keys_edit, keys_pres, base_kv_deltas


def run_three_editors_7x7(
    wrapper: e23.UnifiedCausalLMWrapper,
    base_down_fp32: list[torch.Tensor],
    encs: dict[str, dict[str, Any]],
    table: np.ndarray,
    fisher_diag: torch.Tensor,
    keys_edit: list[np.ndarray],
    keys_pres: list[np.ndarray],
    base_kv_deltas: np.ndarray,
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

    memit_qr = e23.precompute_memit_right_qr(keys_edit, keys_pres, dev)
    alpha_qr = e23.precompute_alphaedit_right_qr(keys_edit, keys_pres, dev)

    def eval_real_hits() -> int:
        preds = wrapper.forward_last_logits(encs["real"]).argmax(dim=-1).cpu().tolist()
        return sum(int(wrapper.tok.decode([pid]).strip().lower().startswith(ans.lower()[:4])) for pid, (_, ans) in zip(preds, e23.REAL_FACTS))

    def eval_free_gen(desired_84: list[str]) -> float:
        fw = wrapper.greedy_first_words(test_target_prompts, max_new_tokens=3)
        return float(sum(int(got == want.lower()) for got, want in zip(fw, desired_84)) / len(desired_84))

    def score_candidates_on_test(selected_by_name: dict[str, list[dict]]) -> dict[str, Any]:
        rows, ranks, ranks_rel, dev_sel = {}, {}, {}, {}
        for name, cands in selected_by_name.items():
            flip_axes = e23.MASKS_3OF7[name]
            des_tbl = table.copy()
            des_tbl[0, list(flip_axes)] ^= 1
            desired_84 = e23.build_split_examples(des_tbl, "test")[1][:84]
            first_dev_idx = next((i for i, c in enumerate(cands) if valid and e23.passed_edit_axes(c["dev"], flip_axes)), None)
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
                    ev, _ = e23.score_predictions_from_tokens(pred, test_base, test_opp, tkeep)
                    ev["real"] = eval_real_hits()
                    if idx_k == first_dev_idx or (first_dev_idx is None and idx_k == 0):
                        ev["free_gen_target_acc"] = eval_free_gen(desired_84)
                clean = {k: v for k, v in cand.items() if not k.startswith("_")}
                d_ok = e23.passed_edit_axes(cand["dev"], flip_axes)
                t_ok = e23.passed_edit_axes(ev, flip_axes)
                rows[name].append({
                    **clean,
                    "dev_pass": bool(valid and d_ok),
                    "rel_dev_and_test_pass": bool(d_ok and t_ok),
                    "test": ev,
                    "success": bool(valid and t_ok),
                })
            ranks[name] = next((i for i, q in enumerate(rows[name]) if q["success"]), len(e23.BUDGETS))
            ranks_rel[name] = next((i for i, q in enumerate(rows[name]) if q["rel_dev_and_test_pass"]), len(e23.BUDGETS))
            if first_dev_idx is not None:
                ch = rows[name][first_dev_idx]
                dev_sel[name] = {
                    "dev_found": True,
                    "selected_k": int(ch["budget_k"]),
                    "selected_rank_idx": int(first_dev_idx),
                    "test_success": bool(ch["success"]),
                    "l2": float(ch["l2"]),
                    "retention": float(e23.retained_frac(ch["test"])),
                    "free_gen_target_acc": float(ch["test"]["free_gen_target_acc"]),
                }
            else:
                dev_sel[name] = {
                    "dev_found": False,
                    "selected_k": None,
                    "selected_rank_idx": len(e23.BUDGETS),
                    "test_success": False,
                    "l2": None,
                    "retention": float(e23.retained_frac(rows[name][0]["test"])),
                    "free_gen_target_acc": float(rows[name][0]["test"]["free_gen_target_acc"]),
                }
        with torch.no_grad():
            for l_o, bw in enumerate(base_down_fp32):
                down_params[l_o].copy_(bw.to(torch.bfloat16))
        return {"edits": rows, "ranks": ranks, "ranks_relative": ranks_rel, "dev_selected": dev_sel}

    # 1) Fisher MLP-column Adam editor
    fisher_sel = {}
    for kind, flip_axes in e23.MASKS_3OF7.items():
        des_tbl = table.copy()
        des_tbl[0, list(flip_axes)] ^= 1
        target = e23.encode_word_ids(wrapper.tok, e23.build_split_examples(des_tbl, "train")[1], dev)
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
            accs = e23.group_acc_for_axes(ev, flip_axes)
            if e23.passed_edit_axes(ev, flip_axes):
                return (1, min(accs), sum(accs), -c["l2"], -c["step"])
            return (0, int(e23.retained_frac(ev) >= 0.98 - 1e-12), min(accs), sum(accs), -c["l2"], -c["step"])

        cands = []
        for b_k in e23.BUDGETS:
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
                for step in range(1, max(e23.EDIT_STEPS) + 1):
                    opt.zero_grad(set_to_none=True)
                    lg_e = wrapper.forward_last_logits(encs["train"], ed_idx, batch_size=96).float()
                    (F.cross_entropy(lg_e, ed_targets, reduction="none") * weights).sum().backward()
                    opt.step()
                    if step in e23.EDIT_STEPS:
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
                            dv_ev, _ = e23.score_predictions_from_tokens(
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
        fisher_sel[kind] = [max((c for c in cands if c["budget_k"] == k), key=sort_k) for k in e23.BUDGETS]
    fisher_out = score_candidates_on_test(fisher_sel)

    # 2) & 3) Closed-form pooled top-K singular-component MEMIT and null-space AlphaEdit
    kv_outs = {}
    for ed_key, qr_by_l in (("memit_kv", memit_qr), ("alphaedit_kv", alpha_qr)):
        kv_sel = {}
        for kind, flip_axes in e23.MASKS_3OF7.items():
            masked_deltas = np.zeros_like(base_kv_deltas)
            for r in flip_axes:
                masked_deltas[4 * r : 4 * (r + 1), :] = base_kv_deltas[4 * r : 4 * (r + 1), :]
            factors = e23.compute_kv_layer_factors_from_qr(qr_by_l, masked_deltas)
            pool = [(float(sv), l_o, r_i) for l_o, (_u, s_v, _vt) in enumerate(factors) for r_i, sv in enumerate(s_v) if sv > 1e-12]
            pool.sort(key=lambda t: (-t[0], t[1], t[2]))

            def sort_kv(c: dict):
                ev = c["dev"]
                accs = e23.group_acc_for_axes(ev, flip_axes)
                if e23.passed_edit_axes(ev, flip_axes):
                    return (1, min(accs), sum(accs), -c["l2"], -c["step"])
                return (0, int(e23.retained_frac(ev) >= 0.98 - 1e-12), min(accs), sum(accs), -c["l2"], -c["step"])

            cands = []
            for b_k in e23.BUDGETS:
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
                for g_i, alpha in enumerate(e23.KV_GAINS, 1):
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
                        dv_ev, _ = e23.score_predictions_from_tokens(
                            wrapper.forward_last_logits(encs["dev"]).argmax(dim=-1), dev_base, dev_opp, dev_keep
                        )
                        cands.append({"budget_k": int(b_k), "step": int(g_i), "gain_alpha": float(alpha), "l2": float(math.sqrt(l2_sq)), "dev": dv_ev, "_snap_full": snap_f})
            kv_sel[kind] = [max((c for c in cands if c["budget_k"] == k), key=sort_kv) for k in e23.BUDGETS]
        kv_outs[ed_key] = score_candidates_on_test(kv_sel)

    return {
        "fisher_col": fisher_out,
        "memit_kv": kv_outs["memit_kv"],
        "alphaedit_kv": kv_outs["alphaedit_kv"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("e24a", "e24b"), required=True)
    ap.add_argument("--model", choices=("qwen3_4b", "llama31_8b"), required=True)
    ap.add_argument("--phase", choices=("dev", "main"), required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if args.part == "e24b":
        assert args.model == "qwen3_4b", "E24-B 2x2 factorial is locked on qwen3_4b"

    lock_sha = e23.verify_protocol_lock(HERE)
    code_sha = e23.sha256_file(Path(__file__))
    e23.configure_determinism(strict=True)
    e23.verify_exclusive_gpus()
    dev = torch.device("cuda:0")
    args.out.mkdir(parents=True, exist_ok=True)

    tbl_bundle = json.loads((HERE / "tables_p23.json").read_text(encoding="utf-8"))
    if args.phase == "dev":
        all_records = tbl_bundle["e24a_dev"][:1] if args.model == "llama31_8b" else tbl_bundle["e24a_dev"][:2]
    else:
        if args.part == "e24a":
            if args.model == "qwen3_4b":
                all_records = tbl_bundle["e24a_main"]
            else:
                all_records = [r for r in tbl_bundle["e24a_main"] if abs(float(r["rho_bit"]) - 0.25) > 1e-9]
        else:
            all_records = tbl_bundle["e24b_new_main"]

    shard_records = all_records[args.shard :: args.num_shards]

    wrapper = e23.UnifiedCausalLMWrapper(args.model, dev)
    verify_distinct_relation_first_tokens(wrapper.tok)
    lr_install = 1.15e-3 if args.model == "qwen3_4b" else 9.5e-4

    prefix_tuple = tuple(f"model.layers.{i}." for i in wrapper.active_layers)
    stock_top = {
        k: p.detach().cpu().clone()
        for k, p in wrapper.lm.named_parameters()
        if k.startswith(prefix_tuple)
    }

    dummy = np.zeros((16, 7), dtype=np.int64)
    prompts = {sp: e23.build_split_examples(dummy, sp)[0] for sp in ("train", "dev", "test")}
    encs = {sp: wrapper.encode_and_cache(prompts[sp]) for sp in ("train", "dev", "test")}
    encs["real"] = wrapper.encode_and_cache([q for q, _ in e23.REAL_FACTS])
    real_ids = e23.encode_word_ids(wrapper.tok, [a for _, a in e23.REAL_FACTS], dev)
    test_target_prompts = prompts["test"][:84]

    def eval_pair_record(rec_t: dict[str, Any]) -> dict[str, Any]:
        seed = int(rec_t["seed"])
        l_np = np.array(rec_t["L"], dtype=np.int64)
        x_np = np.array(rec_t["X"], dtype=np.int64)
        assert hashlib.sha256(json.dumps(l_np.tolist(), separators=(",", ":")).encode("utf-8")).hexdigest() == rec_t["L_sha256"]
        assert hashlib.sha256(json.dumps(x_np.tolist(), separators=(",", ":")).encode("utf-8")).hexdigest() == rec_t["X_sha256"]

        models_out = []
        for st, table in (("L", l_np), ("X", x_np)):
            tr_target_ids, final_loss = install_world_causal_lm(
                wrapper, stock_top, table, encs["train"], encs["real"], real_ids, seed, steps=336, lr=lr_install
            )
            shift = table.copy()
            shift[0, :] ^= 1
            dev_base = e23.encode_word_ids(wrapper.tok, e23.build_split_examples(table, "dev")[1], dev)
            dev_opp = e23.encode_word_ids(wrapper.tok, e23.build_split_examples(shift, "dev")[1], dev)
            dev_ev, dev_keep = e23.score_predictions_from_tokens(
                wrapper.forward_last_logits(encs["dev"]).argmax(dim=-1), dev_base, dev_opp, None
            )
            test_base = e23.encode_word_ids(wrapper.tok, e23.build_split_examples(table, "test")[1], dev)
            test_opp = e23.encode_word_ids(wrapper.tok, e23.build_split_examples(shift, "test")[1], dev)
            test_ev, tkeep = e23.score_predictions_from_tokens(
                wrapper.forward_last_logits(encs["test"]).argmax(dim=-1), test_base, test_opp, None
            )
            valid = bool(e23.base_admissible(dev_ev) and e23.base_admissible(test_ev))

            base_down_fp32 = [wrapper.down_module(l).weight.detach().float().clone() for l in wrapper.active_layers]
            fisher_diag, preedit, keys_edit, keys_pres, base_kv_deltas = compute_fisher_variants_and_preedit_7x7(
                wrapper, table, encs["train"], tr_target_ids, st
            )
            eds = run_three_editors_7x7(
                wrapper, base_down_fp32, encs, table, fisher_diag, keys_edit, keys_pres, base_kv_deltas,
                seed, dev_base, dev_opp, dev_keep, test_base, test_opp, tkeep, valid, test_target_prompts
            )
            models_out.append({
                "seed": seed,
                "structure": st,
                "rho_bit": float(rec_t["rho_bit"]),
                "pres_coh": int(rec_t["pres_coh"]),
                "pres_mix": int(rec_t["pres_mix"]),
                "base": {"dev": dev_ev, "test": test_ev, "valid": valid, "final_train_loss": final_loss},
                "preedit": preedit,
                "editors": eds,
            })

        return {
            "part": args.part,
            "model_key": args.model,
            "tag": rec_t["tag"],
            "seed": seed,
            "rho_bit": float(rec_t["rho_bit"]),
            "pres_coh": int(rec_t["pres_coh"]),
            "pres_mix": int(rec_t["pres_mix"]),
            "L_sha256": rec_t["L_sha256"],
            "X_sha256": rec_t["X_sha256"],
            "protocol_lock_sha256": lock_sha,
            "code_sha256": code_sha,
            "models": models_out,
        }

    if args.phase == "dev" and args.shard == 0:
        aa_path = args.out / f"{args.part}_{args.model}_aa.json"
        if not aa_path.exists():
            h1 = e23.canonical_hash(eval_pair_record(shard_records[0]))
            h2 = e23.canonical_hash(eval_pair_record(shard_records[0]))
            assert h1 == h2, f"E24 A/A mismatch on {args.part} {args.model}: {h1} != {h2}"
            e23.save_json(aa_path, {"passed": True, "part": args.part, "model_key": args.model, "hashes": [h1, h2], "protocol_lock_sha256": lock_sha, "code_sha256": code_sha})
            e23.report_metric(**{f"{args.part}_{args.model}_aa_passed": 1})
            print(f"[E24 A/A PASSED] {args.part} {args.model} {h1}", flush=True)

    for rec_t in shard_records:
        sd = int(rec_t["seed"])
        dst = args.out / f"{args.part}_{args.model}_{args.phase}_{sd}.json"
        if dst.exists():
            continue
        t0 = time.monotonic()
        res = eval_pair_record(rec_t)
        dt = round(time.monotonic() - t0, 2)
        res["seconds"] = dt
        e23.save_json(dst, res)
        ml, mx = res["models"]
        bf = 0.5 * ((ml["editors"]["fisher_col"]["ranks"]["Q"] - ml["editors"]["fisher_col"]["ranks"]["P"]) + (mx["editors"]["fisher_col"]["ranks"]["P"] - mx["editors"]["fisher_col"]["ranks"]["Q"]))
        ba = 0.5 * ((ml["editors"]["alphaedit_kv"]["ranks"]["Q"] - ml["editors"]["alphaedit_kv"]["ranks"]["P"]) + (mx["editors"]["alphaedit_kv"]["ranks"]["P"] - mx["editors"]["alphaedit_kv"]["ranks"]["Q"]))
        k1f = 0.5 * (
            (int(ml["editors"]["fisher_col"]["edits"]["P"][0]["success"]) - int(ml["editors"]["fisher_col"]["edits"]["Q"][0]["success"]))
            + (int(mx["editors"]["fisher_col"]["edits"]["Q"][0]["success"]) - int(mx["editors"]["fisher_col"]["edits"]["P"][0]["success"]))
        )
        e23.report_metric(seed=sd, rho_bit=res["rho_bit"], pres_coh=res["pres_coh"], pres_mix=res["pres_mix"], fisher_B=bf, fisher_k1_gap=k1f, alpha_B=ba, seconds=dt)
        print(
            f"[E24 {args.part} {args.model} {args.phase}] seed={sd} rho={res['rho_bit']:.2f} pres=({res['pres_coh']},{res['pres_mix']}) "
            f"fisher_k1_gap={k1f:+.2f} fisher_B={bf:+.2f} alpha_B={ba:+.2f} ({dt}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
