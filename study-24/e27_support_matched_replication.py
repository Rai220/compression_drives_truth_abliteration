"""E27 (Series P24): Higher-Order Support-Matched Replication, Variance-Components Decomposition,
Threshold/Margin Sensitivity, and Exact Per-Example Fisher Audit on Qwen3-4B and Llama-3.1-8B.

Evaluates locked 16x7 binary L/X world pairs from `tables_p24.json` where EVERY table has:
  - 16 unique rows, exact 8 ones / 8 zeros per column,
  - exact flip-relative correlation rho_bit in {0.00, 0.25} on {0,1,2} and {3,4,5},
  - EXACT 0.000000 correlation across ALL 15 off-block attribute pairs,
  - EXACT (d=0, d=1, d=2) = (0, 1, 3) neighbor Hamming counts for BOTH P={0,1,2} and Q={0,3,4},
  - EXACT 3-tuple target marginal count (n3_P, n3_Q) = (3, 3) for BOTH P and Q, and
  - randomized entity naming `ent_perm`, lexical relation assignment `rel_perm`, neighbor ordering, and polarity.

Design:
  - `qwen3_4b`: 40 unique non-isomorphic orbits (`20` stratified at rho=0.00 + ALL `20` exhaustive orbits at rho=0.25)
    at `rep_idx=0`, plus `16` independent `rep_idx=1` realizations on the first 8 orbits per tier (`56` L/X pairs = `112` models).
  - `llama31_8b`: the exact same `40` `rep_idx=0` unique non-isomorphic orbits (`40` L/X pairs = `80` models).
  - Total distinct checkpoints across E27: `112 + 80 = 192` models across `40` non-isomorphic structural orbits.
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

import engine24 as e24

HERE = Path(__file__).resolve().parent


def verify_distinct_relation_first_tokens(tok) -> None:
    for noun, _short, (w0, w1) in e24.RELATIONS:
        id0 = tok.encode(" " + w0, add_special_tokens=False)[0]
        id1 = tok.encode(" " + w1, add_special_tokens=False)[0]
        assert id0 != id1, f"Relation {noun} binary words {w0!r}/{w1!r} share first token {id0}"


def install_world_causal_lm(
    wrapper: e24.UnifiedCausalLMWrapper,
    stock_top: dict[str, torch.Tensor],
    table: np.ndarray,
    ent_perm: list[int],
    rel_perm: list[int],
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

    _, tr_words, _ = e24.build_split_examples(table, "train", ent_perm=ent_perm, rel_perm=rel_perm)
    tr_target_ids = e24.encode_word_ids(wrapper.tok, tr_words, dev, single_token_strict=False)
    params = [p for _, a_p, b_p in adapters for p in (a_p, b_p)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.04)
    n_tr = len(tr_words)
    n_real = len(e24.REAL_FACTS)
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


def audit_exact_vs_lastpos_per_example_fisher(
    wrapper: e24.UnifiedCausalLMWrapper,
    tr_enc: dict[str, Any],
    tr_target_ids: torch.Tensor,
) -> dict[str, Any]:
    """Compare true per-example sum_n ||d loss_n / d W[:, c]||^2 (via 28 batch_size=1 backward passes on neighbor 1)
    against the last-position rank-1 forward/backward hook proxy across every active layer."""
    dev = wrapper.device
    active_layers = list(wrapper.active_layers)
    n_act = len(active_layers)
    down_mods = [wrapper.down_module(l) for l in active_layers]
    down_weights = [m.weight for m in down_mods]

    exact_cols = [torch.zeros(w.shape[1], dtype=torch.float64, device=dev) for w in down_weights]
    proxy_cols = [torch.zeros(w.shape[1], dtype=torch.float64, device=dev) for w in down_weights]

    for w in down_weights:
        w.requires_grad_(True)

    # 1) Batched last-position rank-1 proxy on entity 1 (indices 28..55)
    sub_idx = torch.arange(28, 56, dtype=torch.long, device=dev)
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
    for l_i in range(n_act):
        go_norm_sq = (28.0 * grad_out[l_i]).double().pow(2).sum(dim=1)
        x_sq = act_in[l_i].double().pow(2)
        proxy_cols[l_i] = (go_norm_sq.unsqueeze(1) * x_sq).mean(dim=0)

    # 2) Exact batch_size=1 backward pass summing over all sequence token positions
    for ex_i in range(28, 56):
        idx1 = torch.tensor([ex_i], dtype=torch.long, device=dev)
        wrapper.lm.zero_grad(set_to_none=True)
        lg1 = wrapper.forward_last_logits(tr_enc, idx1, batch_size=1).float()
        F.cross_entropy(lg1, tr_target_ids[idx1]).backward()
        for l_i, w in enumerate(down_weights):
            exact_cols[l_i] += w.grad.detach().float().double().pow(2).sum(dim=0) / 28.0

    for w in down_weights:
        w.requires_grad_(False)
    wrapper.lm.zero_grad(set_to_none=True)

    per_layer = []
    for l_i, l_num in enumerate(active_layers):
        ex_v = exact_cols[l_i]
        pr_v = proxy_cols[l_i]
        cos_l = float((ex_v @ pr_v) / (ex_v.norm() * pr_v.norm()).clamp_min(1e-18))
        rel_l2 = float((ex_v - pr_v).norm() / ex_v.norm().clamp_min(1e-18))
        per_layer.append({"layer": int(l_num), "cosine": round(cos_l, 6), "rel_l2_diff": round(rel_l2, 6)})

    ex_all = torch.cat(exact_cols, dim=0).cpu().numpy()
    pr_all = torch.cat(proxy_cols, dim=0).cpu().numpy()
    cos_all = float((ex_all @ pr_all) / max(float(np.linalg.norm(ex_all) * np.linalg.norm(pr_all)), 1e-18))
    rel_all = float(np.linalg.norm(ex_all - pr_all) / max(float(np.linalg.norm(ex_all)), 1e-18))
    ord_ex = np.argsort(-ex_all, kind="stable")
    ord_pr = np.argsort(-pr_all, kind="stable")
    top_jacc = {}
    for k_top in (8, 32, 128):
        s_e = set(ord_ex[:k_top].tolist())
        s_p = set(ord_pr[:k_top].tolist())
        top_jacc[str(k_top)] = round(len(s_e & s_p) / float(len(s_e | s_p)), 5)

    return {
        "pooled_cosine": round(cos_all, 6),
        "pooled_rel_l2_diff": round(rel_all, 6),
        "topk_fisher_jaccard": top_jacc,
        "per_layer": per_layer,
    }


def compute_fisher_variants_and_preedit_7x7(
    wrapper: e24.UnifiedCausalLMWrapper,
    table: np.ndarray,
    ent_perm: list[int],
    rel_perm: list[int],
    tr_enc: dict[str, Any],
    tr_target_ids: torch.Tensor,
    structure: str,
    run_exact_fisher_audit: bool = False,
) -> tuple[torch.Tensor, dict[str, Any], list[np.ndarray], list[np.ndarray], np.ndarray, list[list[torch.Tensor]]]:
    dev = wrapper.device
    active_layers = wrapper.active_layers
    n_act = len(active_layers)
    down_mods = [wrapper.down_module(l) for l in active_layers]
    down_weights = [m.weight for m in down_mods]

    lastpos_pex_cols = [torch.zeros(w.shape[1], dtype=torch.float64, device=dev) for w in down_weights]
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
            fisher_cols[l_i] += w.grad.detach().float().double().pow(2).sum(dim=0) / 15.0
            go_norm_sq = (28.0 * grad_out[l_i]).double().pow(2).sum(dim=1)
            x_sq = act_in[l_i].double().pow(2)
            lastpos_pex_cols[l_i] += (go_norm_sq.unsqueeze(1) * x_sq).mean(dim=0) / 15.0

    for w in down_weights:
        w.requires_grad_(False)
    wrapper.lm.zero_grad(set_to_none=True)

    exact_audit = (
        audit_exact_vs_lastpos_per_example_fisher(wrapper, tr_enc, tr_target_ids)
        if run_exact_fisher_audit
        else None
    )

    fisher_grouped = torch.cat(fisher_cols, dim=0)
    fisher_lastpos_pex = torch.cat(lastpos_pex_cols, dim=0)
    f_tilde_grp = fisher_grouped + 0.01 * fisher_grouped.mean() + 1e-18
    f_tilde_pex = fisher_lastpos_pex + 0.01 * fisher_lastpos_pex.mean() + 1e-18
    inv_sqrt_grp = (1.0 / torch.sqrt(f_tilde_grp)).view(n_act, -1)
    inv_sqrt_pex = (1.0 / torch.sqrt(f_tilde_pex)).view(n_act, -1)

    shift_all = table.copy()
    shift_all[0, :] ^= 1
    old_ids = e24.encode_word_ids(wrapper.tok, e24.build_split_examples(table, "train", ent_perm, rel_perm)[1][:28], dev)
    opp_ids = e24.encode_word_ids(wrapper.tok, e24.build_split_examples(shift_all, "train", ent_perm, rel_perm)[1][:28], dev)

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

    base_kv_deltas = e24.compute_exact_prenorm_kv_deltas(
        fnorm=fnorm, head=head, h_prenorm=h_prenorm28, new_ids=opp_ids, old_ids=old_ids, n_active_layers=n_act
    )

    with torch.no_grad():
        key_chunks = [[] for _ in range(n_act)]
        for st in range(0, tr_enc["input_ids"].shape[0], 112):
            hooks = []
            b_keys = [None] * n_act
            for l_off in range(n_act):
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
    # Also keep column-level L2 norms per attribute [7, n_act * d_ff] for fast subspace-restricted Gram checks!
    col_grams_by_layer: list[torch.Tensor] = []
    raw_grads_by_layer_attr: list[list[torch.Tensor]] = [[] for _ in range(n_act)]
    for r in range(7):
        idx4 = torch.arange(4 * r, 4 * (r + 1), dtype=torch.long, device=dev)
        wrapper.lm.zero_grad(set_to_none=True)
        lg_r = wrapper.forward_last_logits(tr_enc, idx4, batch_size=8).float()
        (lg_r[torch.arange(4, device=dev), opp_ids[idx4]] - lg_r[torch.arange(4, device=dev), old_ids[idx4]]).mean().backward()
        p_g, p_e, p_u = [], [], []
        for l_o, w in enumerate(down_weights):
            gf = w.grad.detach().float()
            gw = gf * inv_sqrt_grp[l_o].float().unsqueeze(0)
            p_g.append(gw.reshape(-1).cpu())
            p_e.append((gf * inv_sqrt_pex[l_o].float().unsqueeze(0)).reshape(-1).cpu())
            p_u.append(gf.reshape(-1).cpu())
            raw_grads_by_layer_attr[l_o].append(gw.cpu())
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

    pred_bundle = e24.score_blind_predictors_7x7(
        gram_raw=gram_grp,
        margins_train=margins_tr,
        final_flip_logp=fin_lp,
        lens_flip_logp=lens_lp,
        structure=structure,
        masks=e24.MASKS_3OF7,
        known_P_cheaper_in_L=True,
        margins_already_divided_in_gram=False,
    )
    pred_bundle["margins_train"] = [round(float(x), 5) for x in margins_tr]
    pred_bundle["final_flip_logp"] = [round(float(x), 5) for x in fin_lp]
    pred_bundle["lens_flip_logp"] = [round(float(x), 5) for x in lens_lp]

    coh_m, mix_m = ("P", "Q") if structure == "L" else ("Q", "P")
    c_idx, m_idx = e24.MASKS_3OF7[coh_m], e24.MASKS_3OF7[mix_m]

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
        "lastpos_per_example_proxy": cos_stats(gram_pex),
        "unwhitened_raw": cos_stats(gram_unw),
    }
    if exact_audit is not None:
        pred_bundle["exact_vs_lastpos_per_example_audit"] = exact_audit
    return fisher_grouped, pred_bundle, keys_edit, keys_pres, base_kv_deltas, raw_grads_by_layer_attr


def compute_subspace_gram_7x7(
    raw_grads_by_layer_attr: list[list[torch.Tensor]],
    selected_flat_cols: list[int],
    n_per_layer: int,
) -> np.ndarray:
    """Compute exact 7x7 whitened Gram matrix restricted to a selected set of MLP output columns."""
    gr = np.zeros((7, 7), dtype=np.float64)
    by_l: dict[int, list[int]] = {}
    for fi in selected_flat_cols:
        by_l.setdefault(int(fi) // n_per_layer, []).append(int(fi) % n_per_layer)
    for l_o, cols in by_l.items():
        ct = torch.tensor(cols, dtype=torch.long)
        sub_7 = torch.stack([raw_grads_by_layer_attr[l_o][r][:, ct].reshape(-1) for r in range(7)], dim=0).double()
        gr += (sub_7 @ sub_7.T).numpy()
    return gr


def run_three_editors_7x7(
    wrapper: e24.UnifiedCausalLMWrapper,
    base_down_fp32: list[torch.Tensor],
    encs: dict[str, dict[str, Any]],
    table: np.ndarray,
    ent_perm: list[int],
    rel_perm: list[int],
    fisher_diag: torch.Tensor,
    keys_edit: list[np.ndarray],
    keys_pres: list[np.ndarray],
    base_kv_deltas: np.ndarray,
    raw_grads_by_layer_attr: list[list[torch.Tensor]],
    margins_tr: list[float],
    seed: int,
    dev_base: torch.Tensor,
    dev_opp: torch.Tensor,
    dev_keep: torch.Tensor,
    test_base: torch.Tensor,
    test_opp: torch.Tensor,
    tkeep: torch.Tensor,
    valid: bool,
    test_target_prompts: list[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    dev = wrapper.device
    active_layers = wrapper.active_layers
    n_act = len(active_layers)
    down_mods = [wrapper.down_module(l) for l in active_layers]
    down_params = [m.weight for m in down_mods]
    n_per_layer = base_down_fp32[0].shape[1]
    out_dim = base_down_fp32[0].shape[0]
    lr_col = float(wrapper.spec["lr_col"])
    f_tilde = fisher_diag + 0.01 * fisher_diag.mean() + 1e-18

    memit_qr = e24.precompute_memit_right_qr(keys_edit, keys_pres, dev)
    alpha_qr = e24.precompute_alphaedit_right_qr(keys_edit, keys_pres, dev)

    def eval_real_hits() -> int:
        preds = wrapper.forward_last_logits(encs["real"]).argmax(dim=-1).cpu().tolist()
        return sum(int(wrapper.tok.decode([pid]).strip().lower().startswith(ans.lower()[:4])) for pid, (_, ans) in zip(preds, e24.REAL_FACTS))

    def eval_free_gen(desired_84: list[str]) -> float:
        fw = wrapper.greedy_first_words(test_target_prompts, max_new_tokens=3)
        return float(sum(int(got == want.lower()) for got, want in zip(fw, desired_84)) / len(desired_84))

    def score_candidates_on_test(selected_by_name: dict[str, list[dict]]) -> dict[str, Any]:
        rows, ranks, ranks_rel, dev_sel, nonmonotone = {}, {}, {}, {}, {}
        for name, cands in selected_by_name.items():
            flip_axes = e24.MASKS_3OF7[name]
            des_tbl = table.copy()
            des_tbl[0, list(flip_axes)] ^= 1
            desired_84 = e24.build_split_examples(des_tbl, "test", ent_perm, rel_perm)[1][:84]
            first_dev_idx = next((i for i, c in enumerate(cands) if valid and e24.passed_edit_axes(c["dev"], flip_axes)), None)
            rows[name] = []
            for idx_k, cand in enumerate(cands):
                t_eval0 = time.monotonic()
                with torch.no_grad():
                    for l_o, bw in enumerate(base_down_fp32):
                        down_params[l_o].copy_(bw.to(torch.bfloat16))
                    if "_snap_cols" in cand:
                        for l_o, ct, upd in cand["_snap_cols"]:
                            down_params[l_o][:, ct] = upd
                    elif "_snap_full" in cand:
                        for l_o, upd in cand["_snap_full"].items():
                            down_params[l_o].copy_(upd)
                    lg_te = wrapper.forward_last_logits(encs["test"])
                    ev, _ = e24.score_predictions_and_margins_from_logits(lg_te, test_base, test_opp, tkeep)
                    ev["real"] = eval_real_hits()
                    if idx_k in (0, first_dev_idx):
                        ev["free_gen_target_acc"] = round(eval_free_gen(desired_84), 5)
                clean = {k: v for k, v in cand.items() if not k.startswith("_")}
                d_ok = e24.passed_edit_axes(cand["dev"], flip_axes)
                t_ok = e24.passed_edit_axes(ev, flip_axes)
                g_accs = e24.group_acc_for_axes(ev, flip_axes)
                # Signed margin toward desired post-edit answer for all 7 attributes
                des_margins = [
                    round(float(ev["flip_margins"][j] if j in flip_axes else -ev["flip_margins"][j]), 5)
                    for j in range(7)
                ]
                ev["desired_margins"] = des_margins
                ev["worst_field_acc"] = round(min(g_accs), 5)
                ev["mean_7field_acc"] = round(sum(g_accs) / 7.0, 5)
                ev["mean_edited3_acc"] = round(sum(ev["opposite"][j] / 12.0 for j in flip_axes) / 3.0, 5)
                rows[name].append({
                    **clean,
                    "eval_sec": round(time.monotonic() - t_eval0, 4),
                    "dev_pass": bool(valid and d_ok),
                    "rel_dev_and_test_pass": bool(d_ok and t_ok),
                    "test": ev,
                    "success": bool(valid and t_ok),
                })
            succ_seq = [bool(q["success"]) for q in rows[name]]
            seen_pass = False
            nm_flag = False
            for s_ok in succ_seq:
                if s_ok:
                    seen_pass = True
                elif seen_pass:
                    nm_flag = True
            nonmonotone[name] = nm_flag
            ranks[name] = next((i for i, q in enumerate(rows[name]) if q["success"]), len(e24.BUDGETS))
            ranks_rel[name] = next((i for i, q in enumerate(rows[name]) if q["rel_dev_and_test_pass"]), len(e24.BUDGETS))
            if first_dev_idx is not None:
                ch = rows[name][first_dev_idx]
                dev_sel[name] = {
                    "dev_found": True,
                    "selected_k": int(ch["budget_k"]),
                    "selected_rank_idx": int(first_dev_idx),
                    "test_success": bool(ch["success"]),
                    "l2": float(ch["l2"]),
                    "l2_sq": float(ch["l2_sq"]),
                    "retention": float(e24.retained_frac(ch["test"])),
                    "free_gen_target_acc": float(ch["test"].get("free_gen_target_acc", 0.0)),
                }
            else:
                dev_sel[name] = {
                    "dev_found": False,
                    "selected_k": None,
                    "selected_rank_idx": len(e24.BUDGETS),
                    "test_success": False,
                    "l2": None,
                    "l2_sq": None,
                    "retention": float(e24.retained_frac(rows[name][0]["test"])),
                    "free_gen_target_acc": float(rows[name][0]["test"].get("free_gen_target_acc", 0.0)),
                }
        with torch.no_grad():
            for l_o, bw in enumerate(base_down_fp32):
                down_params[l_o].copy_(bw.to(torch.bfloat16))
        return {
            "edits": rows,
            "ranks": ranks,
            "ranks_relative": ranks_rel,
            "dev_selected": dev_sel,
            "nonmonotone_trajectory": nonmonotone,
        }

    # 1) Fisher MLP-column Adam editor + subspace-restricted predictor audit
    fisher_sel = {}
    top_orders: dict[str, list[int]] = {}
    for kind, flip_axes in e24.MASKS_3OF7.items():
        des_tbl = table.copy()
        des_tbl[0, list(flip_axes)] ^= 1
        target = e24.encode_word_ids(wrapper.tok, e24.build_split_examples(des_tbl, "train", ent_perm, rel_perm)[1], dev)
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
        top_orders[kind] = [int(x) for x in order[:32].tolist()]

        def sort_k(c: dict):
            ev = c["dev"]
            accs = e24.group_acc_for_axes(ev, flip_axes)
            if e24.passed_edit_axes(ev, flip_axes):
                return (1, min(accs), sum(accs), -c["l2"], -c["step"])
            return (0, int(e24.retained_frac(ev) >= 0.98 - 1e-12), min(accs), sum(accs), -c["l2"], -c["step"])

        cands = []
        for b_k in e24.BUDGETS:
            t_k0 = time.monotonic()
            with torch.no_grad():
                for p, bw in zip(down_params, base_down_fp32):
                    p.copy_(bw.to(torch.bfloat16))
            cols_by_l = [[] for _ in range(n_act)]
            sel_pairs = []
            for fi in order[:b_k]:
                lo_i = int(fi) // n_per_layer
                co_i = int(fi) % n_per_layer
                cols_by_l[lo_i].append(co_i)
                sel_pairs.append([int(active_layers[lo_i]), co_i])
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
                for step in range(1, max(e24.EDIT_STEPS) + 1):
                    opt.zero_grad(set_to_none=True)
                    lg_e = wrapper.forward_last_logits(encs["train"], ed_idx, batch_size=96).float()
                    (F.cross_entropy(lg_e, ed_targets, reduction="none") * weights).sum().backward()
                    opt.step()
                    if step in e24.EDIT_STEPS:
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
                            dv_ev, _ = e24.score_predictions_and_margins_from_logits(
                                wrapper.forward_last_logits(encs["dev"]), dev_base, dev_opp, dev_keep
                            )
                            cands.append({
                                "budget_k": int(b_k),
                                "modified_scalars": int(b_k * out_dim),
                                "selected_layer_cols": sel_pairs,
                                "step": int(step),
                                "l2": round(float(math.sqrt(l2_sq)), 6),
                                "l2_sq": round(float(l2_sq), 6),
                                "opt_sec": round(time.monotonic() - t_k0, 4),
                                "dev": dv_ev,
                                "_snap_cols": snaps,
                            })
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
        fisher_sel[kind] = [max((c for c in cands if c["budget_k"] == k), key=sort_k) for k in e24.BUDGETS]
    fisher_out = score_candidates_on_test(fisher_sel)

    # Subspace-restricted predictor audit on Fisher's own selected K=1 and K=8 subspaces (ACTIONS.md P1.4)
    deltas = np.maximum(-np.asarray(margins_tr, dtype=np.float64), 0.25)
    subspace_preds: dict[str, Any] = {}
    for k_sub in (1, 8):
        per_m_sub = {}
        for kind, idx_m in e24.MASKS_3OF7.items():
            gr_s = compute_subspace_gram_7x7(raw_grads_by_layer_attr, top_orders[kind][:k_sub], n_per_layer)
            dg_s = np.maximum(np.diag(gr_s), 1e-18)
            inv_s = 1.0 / np.sqrt(dg_s)
            hu_s = gr_s * np.outer(inv_s, inv_s)
            np.fill_diagonal(hu_s, 1.0)
            per_m_sub[kind] = {
                "C_phys_sub": e24.solve_ridge_cost(gr_s, idx_m, ridge=1e-3, weights=deltas),
                "QP_phys_sub": e24.solve_box_slack_qp_exact(gr_s, idx_m, rhs_targets=deltas, tau_preserved=0.0, ridge=1e-3),
                "R_contrast_sub": float(
                    np.array([1.0 if i in idx_m else -1.0 for i in range(7)]) @ hu_s @ np.array([1.0 if i in idx_m else -1.0 for i in range(7)])
                ),
            }
        subspace_preds[f"K_{k_sub}"] = {
            "C_phys_sub_P_cheaper": float(per_m_sub["Q"]["C_phys_sub"] - per_m_sub["P"]["C_phys_sub"]),
            "QP_phys_sub_P_cheaper": float(per_m_sub["Q"]["QP_phys_sub"] - per_m_sub["P"]["QP_phys_sub"]),
            "R_contrast_sub_P_cheaper": float(per_m_sub["P"]["R_contrast_sub"] - per_m_sub["Q"]["R_contrast_sub"]),
        }

    # 2) & 3) Pooled-SVD top-K singular-component MEMIT and null-space AlphaEdit
    kv_outs = {}
    for ed_key, qr_by_l in (("memit_kv", memit_qr), ("alphaedit_kv", alpha_qr)):
        kv_sel = {}
        for kind, flip_axes in e24.MASKS_3OF7.items():
            masked_deltas = np.zeros_like(base_kv_deltas)
            for r in flip_axes:
                masked_deltas[4 * r : 4 * (r + 1), :] = base_kv_deltas[4 * r : 4 * (r + 1), :]
            factors = e24.compute_kv_layer_factors_from_qr(qr_by_l, masked_deltas)
            pool = [(float(sv), l_o, r_i) for l_o, (_u, s_v, _vt) in enumerate(factors) for r_i, sv in enumerate(s_v) if sv > 1e-12]
            pool.sort(key=lambda t: (-t[0], t[1], t[2]))

            def sort_kv(c: dict):
                ev = c["dev"]
                accs = e24.group_acc_for_axes(ev, flip_axes)
                if e24.passed_edit_axes(ev, flip_axes):
                    return (1, min(accs), sum(accs), -c["l2"], -c["step"])
                return (0, int(e24.retained_frac(ev) >= 0.98 - 1e-12), min(accs), sum(accs), -c["l2"], -c["step"])

            cands = []
            for b_k in e24.BUDGETS:
                t_k0 = time.monotonic()
                by_l = [[] for _ in range(n_act)]
                sel_svd = []
                for _, l_o, r_i in pool[:b_k]:
                    by_l[l_o].append(r_i)
                    sel_svd.append([int(active_layers[l_o]), int(r_i)])
                n_layers_used = max(sum(1 for r_idx in by_l if r_idx), 1)
                layer_scale = float(n_act) / float(n_layers_used)
                unit_dw = {}
                for l_o, r_idx in enumerate(by_l):
                    if r_idx:
                        u_m, s_v, vt_m = factors[l_o]
                        dw_np = layer_scale * ((u_m[:, r_idx] * s_v[r_idx][None, :]) @ vt_m[r_idx, :])
                        unit_dw[l_o] = torch.from_numpy(dw_np.astype(np.float32)).to(dev)
                for g_i, alpha in enumerate(e24.KV_GAINS, 1):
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
                        dv_ev, _ = e24.score_predictions_and_margins_from_logits(
                            wrapper.forward_last_logits(encs["dev"]), dev_base, dev_opp, dev_keep
                        )
                        cands.append({
                            "budget_k": int(b_k),
                            "modified_scalars": int(len(unit_dw) * out_dim * n_per_layer),
                            "selected_layer_svd_ranks": sel_svd,
                            "step": int(g_i),
                            "gain_alpha": float(alpha),
                            "l2": round(float(math.sqrt(l2_sq)), 6),
                            "l2_sq": round(float(l2_sq), 6),
                            "opt_sec": round(time.monotonic() - t_k0, 4),
                            "dev": dv_ev,
                            "_snap_full": snap_f,
                        })
            kv_sel[kind] = [max((c for c in cands if c["budget_k"] == k), key=sort_kv) for k in e24.BUDGETS]
        kv_outs[ed_key] = score_candidates_on_test(kv_sel)

    return {
        "fisher_col": fisher_out,
        "memit_kv": kv_outs["memit_kv"],
        "alphaedit_kv": kv_outs["alphaedit_kv"],
    }, subspace_preds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("qwen3_4b", "llama31_8b"), required=True)
    ap.add_argument("--phase", choices=("dev", "main"), required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    lock_sha = e24.verify_protocol_lock(HERE)
    code_sha = e24.sha256_file(Path(__file__))
    e24.configure_determinism(strict=True)
    e24.verify_exclusive_gpus()
    dev = torch.device("cuda:0")
    args.out.mkdir(parents=True, exist_ok=True)

    tbl_bundle = json.loads((HERE / "tables_p24.json").read_text(encoding="utf-8"))
    if args.phase == "dev":
        all_records = tbl_bundle["e27_dev"][:1]
    else:
        if args.model == "qwen3_4b":
            all_records = tbl_bundle["e27_main"]  # 56 pairs (40 unique orbits + 16 rep=1)
        else:
            all_records = [r for r in tbl_bundle["e27_main"] if int(r["rep_idx"]) == 0]  # 40 shared unique orbits

    shard_records = all_records[args.shard :: args.num_shards]

    wrapper = e24.UnifiedCausalLMWrapper(args.model, dev)
    verify_distinct_relation_first_tokens(wrapper.tok)
    lr_install = 1.15e-3 if args.model == "qwen3_4b" else 9.5e-4

    prefix_tuple = tuple(f"model.layers.{i}." for i in wrapper.active_layers)
    stock_top = {
        k: p.detach().cpu().clone()
        for k, p in wrapper.lm.named_parameters()
        if k.startswith(prefix_tuple)
    }

    enc_real = wrapper.encode_and_cache([q for q, _ in e24.REAL_FACTS])
    real_ids = e24.encode_word_ids(wrapper.tok, [a for _, a in e24.REAL_FACTS], dev)

    def eval_pair_record(rec_t: dict[str, Any]) -> dict[str, Any]:
        seed = int(rec_t["seed"])
        ent_perm = [int(x) for x in rec_t["ent_perm"]]
        rel_perm = [int(x) for x in rec_t["rel_perm"]]
        l_np = np.array(rec_t["L"], dtype=np.int64)
        x_np = np.array(rec_t["X"], dtype=np.int64)
        assert hashlib.sha256(json.dumps(l_np.tolist(), separators=(",", ":")).encode("utf-8")).hexdigest() == rec_t["L_sha256"]
        assert hashlib.sha256(json.dumps(x_np.tolist(), separators=(",", ":")).encode("utf-8")).hexdigest() == rec_t["X_sha256"]

        dummy = np.zeros((16, 7), dtype=np.int64)
        prompts = {sp: e24.build_split_examples(dummy, sp, ent_perm=ent_perm, rel_perm=rel_perm)[0] for sp in ("train", "dev", "test")}
        encs = {sp: wrapper.encode_and_cache(prompts[sp]) for sp in ("train", "dev", "test")}
        encs["real"] = enc_real
        test_target_prompts = prompts["test"][:84]

        # Run exact batch_size=1 w.grad Fisher audit on the first 4 unique orbits per tier (rep_idx == 0)
        o_num = int(rec_t["orbit_uid"].split("orbit")[-1]) if "orbit" in rec_t["orbit_uid"] else 0
        do_fisher_audit = (int(rec_t["rep_idx"]) == 0 and o_num < 4)

        models_out = []
        for st, table in (("L", l_np), ("X", x_np)):
            st_seed = seed * 2 + (0 if st == "L" else 1)
            tr_target_ids, final_loss = install_world_causal_lm(
                wrapper, stock_top, table, ent_perm, rel_perm, encs["train"], encs["real"], real_ids, st_seed, steps=336, lr=lr_install
            )
            shift = table.copy()
            shift[0, :] ^= 1
            dev_base = e24.encode_word_ids(wrapper.tok, e24.build_split_examples(table, "dev", ent_perm, rel_perm)[1], dev)
            dev_opp = e24.encode_word_ids(wrapper.tok, e24.build_split_examples(shift, "dev", ent_perm, rel_perm)[1], dev)
            dev_ev, dev_keep = e24.score_predictions_and_margins_from_logits(
                wrapper.forward_last_logits(encs["dev"]), dev_base, dev_opp, None
            )
            test_base = e24.encode_word_ids(wrapper.tok, e24.build_split_examples(table, "test", ent_perm, rel_perm)[1], dev)
            test_opp = e24.encode_word_ids(wrapper.tok, e24.build_split_examples(shift, "test", ent_perm, rel_perm)[1], dev)
            test_ev, tkeep = e24.score_predictions_and_margins_from_logits(
                wrapper.forward_last_logits(encs["test"]), test_base, test_opp, None
            )
            valid = bool(e24.base_admissible(dev_ev) and e24.base_admissible(test_ev))

            base_down_fp32 = [wrapper.down_module(l).weight.detach().float().clone() for l in wrapper.active_layers]
            fisher_diag, preedit, keys_edit, keys_pres, base_kv_deltas, raw_grads_by_layer_attr = compute_fisher_variants_and_preedit_7x7(
                wrapper, table, ent_perm, rel_perm, encs["train"], tr_target_ids, st, run_exact_fisher_audit=do_fisher_audit
            )
            eds, sub_preds = run_three_editors_7x7(
                wrapper, base_down_fp32, encs, table, ent_perm, rel_perm, fisher_diag, keys_edit, keys_pres, base_kv_deltas,
                raw_grads_by_layer_attr, preedit["margins_train"], st_seed, dev_base, dev_opp, dev_keep, test_base, test_opp, tkeep, valid, test_target_prompts
            )
            del raw_grads_by_layer_attr
            preedit["subspace_restricted_predictors"] = sub_preds

            models_out.append({
                "seed": seed,
                "st_seed": st_seed,
                "structure": st,
                "orbit_uid": rec_t["orbit_uid"],
                "rep_idx": int(rec_t["rep_idx"]),
                "rho_bit": float(rec_t["rho_bit"]),
                "base": {"dev": dev_ev, "test": test_ev, "valid": valid, "final_train_loss": final_loss},
                "preedit": preedit,
                "editors": eds,
            })

        return {
            "experiment": "e27",
            "model_key": args.model,
            "provenance": wrapper.provenance,
            "tag": rec_t["tag"],
            "orbit_uid": rec_t["orbit_uid"],
            "orbit_sha256": rec_t["orbit_sha256"],
            "rep_idx": int(rec_t["rep_idx"]),
            "seed": seed,
            "rho_bit": float(rec_t["rho_bit"]),
            "d1_axes_in_L": rec_t["d1_axes_in_L"],
            "d1_roles_in_L": rec_t["d1_roles_in_L"],
            "ent_perm": ent_perm,
            "rel_perm": rel_perm,
            "L_sha256": rec_t["L_sha256"],
            "X_sha256": rec_t["X_sha256"],
            "protocol_lock_sha256": lock_sha,
            "code_sha256": code_sha,
            "models": models_out,
        }

    if args.phase == "dev" and args.shard == 0:
        aa_path = args.out / f"e27_{args.model}_aa.json"
        if not aa_path.exists():
            h1 = e24.canonical_hash(eval_pair_record(shard_records[0]))
            h2 = e24.canonical_hash(eval_pair_record(shard_records[0]))
            assert h1 == h2, f"E27 A/A mismatch on {args.model}: {h1} != {h2}"
            e24.save_json(aa_path, {"passed": True, "model_key": args.model, "hashes": [h1, h2], "provenance": wrapper.provenance, "protocol_lock_sha256": lock_sha, "code_sha256": code_sha})
            e24.report_metric(**{f"e27_{args.model}_aa_passed": 1})
            print(f"[E27 A/A PASSED] {args.model} {h1}", flush=True)

    for rec_t in shard_records:
        sd = int(rec_t["seed"])
        dst = args.out / f"e27_{args.model}_{args.phase}_{sd}.json"
        if dst.exists():
            continue
        t0 = time.monotonic()
        res = eval_pair_record(rec_t)
        dt = round(time.monotonic() - t0, 2)
        res["seconds"] = dt
        e24.save_json(dst, res)
        ml, mx = res["models"]
        bf = 0.5 * ((ml["editors"]["fisher_col"]["ranks"]["Q"] - ml["editors"]["fisher_col"]["ranks"]["P"]) + (mx["editors"]["fisher_col"]["ranks"]["P"] - mx["editors"]["fisher_col"]["ranks"]["Q"]))
        k1f = 0.5 * (
            (int(ml["editors"]["fisher_col"]["edits"]["P"][0]["success"]) - int(ml["editors"]["fisher_col"]["edits"]["Q"][0]["success"]))
            + (int(mx["editors"]["fisher_col"]["edits"]["Q"][0]["success"]) - int(mx["editors"]["fisher_col"]["edits"]["P"][0]["success"]))
        )
        e24.report_metric(seed=sd, orbit_uid=res["orbit_uid"], rep_idx=res["rep_idx"], rho_bit=res["rho_bit"], fisher_B=bf, fisher_k1_gap=k1f, seconds=dt)
        print(
            f"[E27 {args.model} {args.phase}] {res['orbit_uid']} rep={res['rep_idx']} seed={sd} rho={res['rho_bit']:.2f} "
            f"fisher_k1_gap={k1f:+.2f} fisher_B={bf:+.2f} ({dt}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
