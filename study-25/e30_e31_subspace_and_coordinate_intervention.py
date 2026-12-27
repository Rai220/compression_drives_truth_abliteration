"""E30 & E31 (Series P25): Prospective `dev -> test` Subspace Cost Prediction vs. Full Space & Simple Baselines (E30)
and 4-Mode Interventional Coordinate-Selection Experiment on Identical Pre-Edit Weights (E31).

Design (locked in `tables_p25.json` & `PROTOCOL_LOCK.json` prior to any `main` GPU run):
  - `E30` (`60` strictly non-isomorphic fresh support-matched orbits per backbone, `0` overlap with P24):
      * `30` fresh 16x7 rho_bit = 0.00 support-matched orbits + `30` fresh 32x7 (N_ent=32, 48 training passes)
        rho_bit = 0.25 (d0,d1,d2)=(0,2,6), n3=6 support-matched orbits (`120` checkpoints on Qwen3-4B +
        `120` checkpoints on Llama-3.1-8B = `240` distinct checkpoints; orbit is sole unit of analysis).
      * Stores BOTH unsubtracted subspace costs `(P, Q)` via `compute_subspace_predictor_pair(..., rtol=1e-8)`
        for mask-specific `top-K_0`, symmetric shared `top-K_0`, and union `S_P U S_Q` at K_0 in {1, 2, 4, 8}.
      * Selects candidate norms strictly on `dev` (fixed K_0=1 primary; nested grid K in {1,2,4,8,16,32} with
        explicit nested-subspace carryover on `dev` secondary) and opens `test` once at the end.
  - `E31` (`40` fresh orbits = `80` checkpoints on Qwen3-4B + `80` checkpoints on Llama-3.1-8B = `160` checkpoints):
      * Evaluates `Own`, `Shared` (symmetric quadratic energy), `Swapped`, and `Random-Layer-Matched` (4 draws)
        on identical pre-edit weights, identical Adam optimizer/steps, identical retention batch/weights, and
        identical `dev -> test` selection rule across fixed budgets K in {1, 2, 4}.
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

import engine25 as e25
import matched_tables25 as mt25

HERE = Path(__file__).resolve().parent


def verify_tokenizer_words(tok) -> None:
    for noun, _short, (w0, w1) in e25.RELATIONS:
        id0 = tok.encode(" " + w0, add_special_tokens=False)[0]
        id1 = tok.encode(" " + w1, add_special_tokens=False)[0]
        assert id0 != id1, f"Relation {noun} binary words {w0!r}/{w1!r} share first token {id0}"
    for r_name in e25.REPUBLICS_32:
        assert len(tok.encode(" " + r_name, add_special_tokens=False)) >= 1, f"Empty tokenization for {r_name!r}"


def install_world_causal_lm(
    wrapper: e25.UnifiedCausalLMWrapper,
    stock_top: dict[str, torch.Tensor],
    table: np.ndarray,
    ent_perm: list[int],
    rel_perm: list[int],
    tr_enc: dict[str, Any],
    real_enc: dict[str, Any],
    real_ids: torch.Tensor,
    seed: int,
    n_passes: int = 48,
    lr: float = 1.15e-3,
) -> tuple[torch.Tensor, float]:
    """Install binary world table with identical 48 full passes per fact for both N_ent=16 (336 steps) and N_ent=32 (672 steps)."""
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

    _, tr_words, _ = e25.build_split_examples(table, "train", ent_perm=ent_perm, rel_perm=rel_perm)
    tr_target_ids = e25.encode_word_ids(wrapper.tok, tr_words, dev, single_token_strict=False)
    params = [p for _, a_p, b_p in adapters for p in (a_p, b_p)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.04)
    n_tr = len(tr_words)
    assert n_tr % 64 == 0
    n_real = len(e25.REAL_FACTS)
    total_steps = int(n_passes) * (n_tr // 64)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1.6e-4)
    np_rng = np.random.default_rng(seed * 10 + 99)

    losses = []
    try:
        for _ in range(int(n_passes)):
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
    n_tail = n_tr // 64
    return tr_target_ids, float(np.mean(losses[-n_tail:]))


def compute_fisher_and_preedit_7x7(
    wrapper: e25.UnifiedCausalLMWrapper,
    table: np.ndarray,
    ent_perm: list[int],
    rel_perm: list[int],
    tr_enc: dict[str, Any],
    tr_target_ids: torch.Tensor,
    structure: str,
) -> tuple[torch.Tensor, dict[str, Any], list[np.ndarray], list[np.ndarray], np.ndarray, list[list[torch.Tensor]]]:
    dev = wrapper.device
    n_ent = int(table.shape[0])
    n_neigh = float(n_ent - 1)
    active_layers = wrapper.active_layers
    n_act = len(active_layers)
    down_mods = [wrapper.down_module(l) for l in active_layers]
    down_weights = [m.weight for m in down_mods]

    lastpos_pex_cols = [torch.zeros(w.shape[1], dtype=torch.float64, device=dev) for w in down_weights]
    fisher_cols = [torch.zeros(w.shape[1], dtype=torch.float64, device=dev) for w in down_weights]
    for w in down_weights:
        w.requires_grad_(True)

    for e_id in range(1, n_ent):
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
            fisher_cols[l_i] += w.grad.detach().float().double().pow(2).sum(dim=0) / n_neigh
            go_norm_sq = (28.0 * grad_out[l_i]).double().pow(2).sum(dim=1)
            x_sq = act_in[l_i].double().pow(2)
            lastpos_pex_cols[l_i] += (go_norm_sq.unsqueeze(1) * x_sq).mean(dim=0) / n_neigh

    for w in down_weights:
        w.requires_grad_(False)
    wrapper.lm.zero_grad(set_to_none=True)

    fisher_grouped = torch.cat(fisher_cols, dim=0)
    fisher_lastpos_pex = torch.cat(lastpos_pex_cols, dim=0)
    f_tilde_grp = fisher_grouped + 0.01 * fisher_grouped.mean() + 1e-18
    f_tilde_pex = fisher_lastpos_pex + 0.01 * fisher_lastpos_pex.mean() + 1e-18
    inv_sqrt_grp = (1.0 / torch.sqrt(f_tilde_grp)).view(n_act, -1)
    inv_sqrt_pex = (1.0 / torch.sqrt(f_tilde_pex)).view(n_act, -1)

    shift_all = table.copy()
    shift_all[0, :] ^= 1
    old_ids = e25.encode_word_ids(wrapper.tok, e25.build_split_examples(table, "train", ent_perm, rel_perm)[1][:28], dev)
    opp_ids = e25.encode_word_ids(wrapper.tok, e25.build_split_examples(shift_all, "train", ent_perm, rel_perm)[1][:28], dev)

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

    base_kv_deltas = e25.compute_exact_prenorm_kv_deltas(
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

    pred_bundle = e25.score_blind_predictors_7x7(
        gram_raw=gram_grp,
        margins_train=margins_tr,
        final_flip_logp=fin_lp,
        lens_flip_logp=lens_lp,
        structure=structure,
        masks=e25.MASKS_3OF7,
        known_P_cheaper_in_L=True,
        margins_already_divided_in_gram=False,
        rtol=e25.RTOL_DEFAULT,
    )
    pred_bundle["margins_train"] = [round(float(x), 5) for x in margins_tr]
    pred_bundle["final_flip_logp"] = [round(float(x), 5) for x in fin_lp]
    pred_bundle["lens_flip_logp"] = [round(float(x), 5) for x in lens_lp]

    coh_m, mix_m = ("P", "Q") if structure == "L" else ("Q", "P")
    c_idx, m_idx = e25.MASKS_3OF7[coh_m], e25.MASKS_3OF7[mix_m]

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
    return fisher_grouped, pred_bundle, keys_edit, keys_pres, base_kv_deltas, raw_grads_by_layer_attr


def compute_subspace_gram_7x7(
    raw_grads_by_layer_attr: list[list[torch.Tensor]],
    selected_flat_cols: list[int],
    n_per_layer: int,
) -> np.ndarray:
    gr = np.zeros((7, 7), dtype=np.float64)
    by_l: dict[int, list[int]] = {}
    for fi in selected_flat_cols:
        by_l.setdefault(int(fi) // n_per_layer, []).append(int(fi) % n_per_layer)
    for l_o, cols in by_l.items():
        ct = torch.tensor(cols, dtype=torch.long)
        sub_7 = torch.stack([raw_grads_by_layer_attr[l_o][r][:, ct].reshape(-1) for r in range(7)], dim=0).double()
        gr += (sub_7 @ sub_7.T).numpy()
    return gr


def score_gram_for_mask(gr_s: np.ndarray, idx_m: tuple[int, ...], deltas: np.ndarray) -> dict[str, float]:
    dg_s = np.maximum(np.diag(gr_s), 1e-18)
    inv_s = 1.0 / np.sqrt(dg_s)
    hu_s = gr_s * np.outer(inv_s, inv_s)
    np.fill_diagonal(hu_s, 1.0)
    t_v = np.array([1.0 if i in idx_m else -1.0 for i in range(7)], dtype=np.float64)
    return {
        "C_phys_sub": e25.solve_ridge_cost(gr_s, idx_m, ridge=1e-3, weights=deltas),
        "QP_phys_sub": e25.solve_box_slack_qp_exact(gr_s, idx_m, rhs_targets=deltas, tau_preserved=0.0, ridge=1e-3),
        "diagonal_sub": float(sum((deltas[i] ** 2) / dg_s[i] for i in idx_m)),
        "R_contrast_sub": float(t_v @ hu_s @ t_v),
    }


def run_e30_and_e31_on_checkpoint(
    wrapper: e25.UnifiedCausalLMWrapper,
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
    st_seed: int,
    dev_base: torch.Tensor,
    dev_opp: torch.Tensor,
    dev_keep: torch.Tensor,
    test_base: torch.Tensor,
    test_opp: torch.Tensor,
    tkeep: torch.Tensor,
    valid: bool,
    test_target_prompts: list[str],
    run_e31: bool,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    dev = wrapper.device
    n_ent = int(table.shape[0])
    active_layers = list(wrapper.active_layers)
    n_act = len(active_layers)
    down_mods = [wrapper.down_module(l) for l in active_layers]
    down_params = [m.weight for m in down_mods]
    n_per_layer = base_down_fp32[0].shape[1]
    out_dim = base_down_fp32[0].shape[0]
    lr_col = float(wrapper.spec["lr_col"])
    f_tilde = fisher_diag + 0.01 * fisher_diag.mean() + 1e-18

    # 1) Pre-edit Fisher column rankings s^(P), s^(Q), and symmetric shared s^(sym)
    rng_ret = np.random.default_rng(510 + st_seed)
    ret_idx = np.concatenate([rng_ret.choice(28, size=3, replace=False) + 28 * ent for ent in range(1, n_ent)])
    ed_idx = torch.as_tensor(np.r_[np.arange(28), ret_idx], dtype=torch.long, device=dev)
    weights = torch.empty(len(ed_idx), device=dev)
    weights[:28] = 0.5 / 28.0
    weights[28:] = 0.5 / float(len(ret_idx))

    s_by_mask: dict[str, np.ndarray] = {}
    top_orders: dict[str, list[int]] = {}
    targets_train_by_mask: dict[str, torch.Tensor] = {}
    desired_84_by_mask: dict[str, list[str]] = {}

    for kind, flip_axes in e25.MASKS_3OF7.items():
        des_tbl = table.copy()
        des_tbl[0, list(flip_axes)] ^= 1
        target_tr = e25.encode_word_ids(wrapper.tok, e25.build_split_examples(des_tbl, "train", ent_perm, rel_perm)[1], dev)
        targets_train_by_mask[kind] = target_tr
        desired_84_by_mask[kind] = e25.build_split_examples(des_tbl, "test", ent_perm, rel_perm)[1][:84]

        with torch.no_grad():
            for p, bw in zip(down_params, base_down_fp32):
                p.copy_(bw.to(torch.bfloat16))
        for p in down_params:
            p.requires_grad_(True)
        wrapper.lm.zero_grad(set_to_none=True)
        lg28 = wrapper.forward_last_logits(encs["train"], torch.arange(28, device=dev), batch_size=32).float()
        F.cross_entropy(lg28, target_tr[:28]).backward()
        g_col = torch.cat([p.grad.detach().float().double().square().sum(0).sqrt() for p in down_params])
        for p in down_params:
            p.requires_grad_(False)
        wrapper.lm.zero_grad(set_to_none=True)
        s_vec = (g_col / torch.sqrt(f_tilde)).cpu().numpy()
        s_by_mask[kind] = s_vec
        top_orders[kind] = [int(x) for x in np.argsort(-s_vec, kind="stable")[:64].tolist()]

    s_sym = np.sqrt(0.5 * (s_by_mask["P"] ** 2 + s_by_mask["Q"] ** 2))
    shared_order = [int(x) for x in np.argsort(-s_sym, kind="stable")[:64].tolist()]

    # 2) Pre-edit subspace predictors storing BOTH unsubtracted (P, Q) values before subtraction!
    deltas = np.maximum(-np.asarray(margins_tr, dtype=np.float64), 0.25)
    subspace_preds: dict[str, Any] = {}
    for k_sub in (1, 2, 4, 8):
        pm_own = {
            kind: score_gram_for_mask(compute_subspace_gram_7x7(raw_grads_by_layer_attr, top_orders[kind][:k_sub], n_per_layer), idx_m, deltas)
            for kind, idx_m in e25.MASKS_3OF7.items()
        }
        gr_sh = compute_subspace_gram_7x7(raw_grads_by_layer_attr, shared_order[:k_sub], n_per_layer)
        pm_sh = {kind: score_gram_for_mask(gr_sh, idx_m, deltas) for kind, idx_m in e25.MASKS_3OF7.items()}
        un_cols = sorted(set(top_orders["P"][:k_sub]) | set(top_orders["Q"][:k_sub]))
        gr_un = compute_subspace_gram_7x7(raw_grads_by_layer_attr, un_cols, n_per_layer)
        pm_un = {kind: score_gram_for_mask(gr_un, idx_m, deltas) for kind, idx_m in e25.MASKS_3OF7.items()}

        subspace_preds[f"K_{k_sub}"] = {
            "mask_specific": {
                "C_phys_sub": e25.compute_subspace_predictor_pair(pm_own["P"]["C_phys_sub"], pm_own["Q"]["C_phys_sub"]),
                "QP_phys_sub": e25.compute_subspace_predictor_pair(pm_own["P"]["QP_phys_sub"], pm_own["Q"]["QP_phys_sub"]),
                "diagonal_sub": e25.compute_subspace_predictor_pair(pm_own["P"]["diagonal_sub"], pm_own["Q"]["diagonal_sub"]),
                "R_contrast_sub": e25.compute_subspace_predictor_pair(pm_own["P"]["R_contrast_sub"], pm_own["Q"]["R_contrast_sub"], higher_is_cheaper=True),
            },
            "shared_sym": {
                "C_phys_sub": e25.compute_subspace_predictor_pair(pm_sh["P"]["C_phys_sub"], pm_sh["Q"]["C_phys_sub"]),
                "QP_phys_sub": e25.compute_subspace_predictor_pair(pm_sh["P"]["QP_phys_sub"], pm_sh["Q"]["QP_phys_sub"]),
                "diagonal_sub": e25.compute_subspace_predictor_pair(pm_sh["P"]["diagonal_sub"], pm_sh["Q"]["diagonal_sub"]),
                "R_contrast_sub": e25.compute_subspace_predictor_pair(pm_sh["P"]["R_contrast_sub"], pm_sh["Q"]["R_contrast_sub"], higher_is_cheaper=True),
            },
            "union": {
                "C_phys_sub": e25.compute_subspace_predictor_pair(pm_un["P"]["C_phys_sub"], pm_un["Q"]["C_phys_sub"]),
                "diagonal_sub": e25.compute_subspace_predictor_pair(pm_un["P"]["diagonal_sub"], pm_un["Q"]["diagonal_sub"]),
            },
        }

    def eval_real_hits() -> int:
        preds = wrapper.forward_last_logits(encs["real"]).argmax(dim=-1).cpu().tolist()
        return sum(int(wrapper.tok.decode([pid]).strip().lower().startswith(ans.lower()[:4])) for pid, (_, ans) in zip(preds, e25.REAL_FACTS))

    def eval_free_gen(desired_84: list[str]) -> float:
        fw = wrapper.greedy_first_words(test_target_prompts, max_new_tokens=3)
        return float(sum(int(got == want.lower()) for got, want in zip(fw, desired_84)) / len(desired_84))

    def make_dev_min_norm_key(flip_axes: tuple[int, ...]):
        def _key(c: dict[str, Any]):
            ev = c["dev"]
            accs = e25.group_acc_for_axes(ev, flip_axes)
            if e25.passed_edit_axes(ev, flip_axes):
                return (1, -float(c["l2_sq"]), -int(c["origin_budget_k"]), -int(c["step"]))
            return (0, int(e25.retained_frac(ev) >= 0.98 - 1e-12), min(accs), sum(accs), -float(c["l2_sq"]), -int(c["step"]))
        return _key

    def optimize_fixed_column_set(flat_cols: list[int], kind: str) -> dict[str, Any]:
        """Optimize inside `flat_cols` on `train` and select the min-norm `dev`-passing snapshot strictly on `dev`."""
        flip_axes = e25.MASKS_3OF7[kind]
        ed_targets = targets_train_by_mask[kind][ed_idx]
        b_k = len(flat_cols)
        t_k0 = time.monotonic()
        with torch.no_grad():
            for p, bw in zip(down_params, base_down_fp32):
                p.copy_(bw.to(torch.bfloat16))
        cols_by_l = [[] for _ in range(n_act)]
        sel_pairs = []
        for fi in flat_cols:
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
        step_cands = []
        try:
            for step in range(1, max(e25.EDIT_STEPS) + 1):
                opt.zero_grad(set_to_none=True)
                lg_e = wrapper.forward_last_logits(encs["train"], ed_idx, batch_size=128).float()
                (F.cross_entropy(lg_e, ed_targets, reduction="none") * weights).sum().backward()
                opt.step()
                if step in e25.EDIT_STEPS:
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
                        dv_ev, _ = e25.score_predictions_and_margins_from_logits(
                            wrapper.forward_last_logits(encs["dev"]), dev_base, dev_opp, dev_keep, n_entities=n_ent
                        )
                        step_cands.append({
                            "budget_k": int(b_k),
                            "origin_budget_k": int(b_k),
                            "carried_over": False,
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
        return max(step_cands, key=make_dev_min_norm_key(flip_axes))

    def eval_cand_on_test(cand: dict[str, Any], kind: str, with_free_gen: bool = False) -> dict[str, Any]:
        flip_axes = e25.MASKS_3OF7[kind]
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
            ev, _ = e25.score_predictions_and_margins_from_logits(lg_te, test_base, test_opp, tkeep, n_entities=n_ent)
            ev["real"] = eval_real_hits()
            if with_free_gen:
                ev["free_gen_target_acc"] = round(eval_free_gen(desired_84_by_mask[kind]), 5)
            for l_o, bw in enumerate(base_down_fp32):
                down_params[l_o].copy_(bw.to(torch.bfloat16))
        clean = {k: v for k, v in cand.items() if not k.startswith("_")}
        d_ok = e25.passed_edit_axes(cand["dev"], flip_axes)
        t_ok = e25.passed_edit_axes(ev, flip_axes)
        g_accs = e25.group_acc_for_axes(ev, flip_axes)
        ev["desired_margins"] = [
            round(float(ev["flip_margins"][j] if j in flip_axes else -ev["flip_margins"][j]), 5)
            for j in range(7)
        ]
        ev["worst_field_acc"] = round(min(g_accs), 5)
        ev["mean_7field_acc"] = round(sum(g_accs) / 7.0, 5)
        ev["mean_edited3_acc"] = round(sum(ev["opposite"][j] / 12.0 for j in flip_axes) / 3.0, 5)
        return {
            **clean,
            "eval_sec": round(time.monotonic() - t_eval0, 4),
            "dev_pass": bool(valid and d_ok),
            "rel_dev_and_test_pass": bool(d_ok and t_ok),
            "test": ev,
            "success": bool(valid and t_ok),
        }

    # 3) E30: Fisher editor across nested budgets K in {1, 2, 4, 8, 16, 32} with explicit `dev` monotonic carryover!
    fisher_raw_cands: dict[str, list[dict[str, Any]]] = {"P": [], "Q": []}
    fisher_carry_rows: dict[str, list[dict[str, Any]]] = {"P": [], "Q": []}
    fisher_raw_rows: dict[str, list[dict[str, Any]]] = {"P": [], "Q": []}
    fisher_dev_min_norm: dict[str, dict[str, Any]] = {}
    fisher_dev_first_k: dict[str, dict[str, Any]] = {}
    fisher_ranks_carry: dict[str, int] = {}
    fisher_ranks_raw: dict[str, int] = {}

    for kind, flip_axes in e25.MASKS_3OF7.items():
        key_fn = make_dev_min_norm_key(flip_axes)
        running_best_dev: dict[str, Any] | None = None
        carry_cands_k = []
        for b_k in e25.BUDGETS:
            raw_c = optimize_fixed_column_set(top_orders[kind][:b_k], kind)
            fisher_raw_cands[kind].append(raw_c)
            if running_best_dev is None or key_fn(raw_c) >= key_fn(running_best_dev):
                running_best_dev = raw_c
                carry_cands_k.append(raw_c)
            else:
                co = dict(running_best_dev)
                co["budget_k"] = int(b_k)
                co["carried_over"] = True
                carry_cands_k.append(co)

        first_dev_idx = next((i for i, c in enumerate(carry_cands_k) if valid and e25.passed_edit_axes(c["dev"], flip_axes)), None)
        evaled_by_origin_k: dict[int, dict[str, Any]] = {}
        for i_k, b_k in enumerate(e25.BUDGETS):
            fg = i_k in (0, len(e25.BUDGETS) - 1, first_dev_idx)
            raw_evaled = eval_cand_on_test(fisher_raw_cands[kind][i_k], kind, with_free_gen=fg)
            fisher_raw_rows[kind].append(raw_evaled)
            evaled_by_origin_k[int(b_k)] = raw_evaled
            cc = carry_cands_k[i_k]
            if not cc["carried_over"]:
                fisher_carry_rows[kind].append(raw_evaled)
            else:
                orig_ev = evaled_by_origin_k[int(cc["origin_budget_k"])]
                if fg and "free_gen_target_acc" not in orig_ev["test"]:
                    orig_ev = eval_cand_on_test(cc, kind, with_free_gen=True)
                    evaled_by_origin_k[int(cc["origin_budget_k"])] = orig_ev
                co_row = dict(orig_ev)
                co_row["budget_k"] = int(b_k)
                co_row["carried_over"] = True
                fisher_carry_rows[kind].append(co_row)

        fisher_ranks_raw[kind] = next((i for i, q in enumerate(fisher_raw_rows[kind]) if q["success"]), len(e25.BUDGETS))
        fisher_ranks_carry[kind] = next((i for i, q in enumerate(fisher_carry_rows[kind]) if q["success"]), len(e25.BUDGETS))

        best_grid = fisher_carry_rows[kind][-1]
        fisher_dev_min_norm[kind] = {
            "dev_found": bool(best_grid["dev_pass"]),
            "origin_budget_k": int(best_grid["origin_budget_k"]) if best_grid["dev_pass"] else None,
            "test_success": bool(best_grid["success"]) if best_grid["dev_pass"] else False,
            "l2_sq": float(best_grid["l2_sq"]) if best_grid["dev_pass"] else None,
            "retention": float(e25.retained_frac(best_grid["test"])),
            "free_gen_target_acc": float(best_grid["test"].get("free_gen_target_acc", 0.0)),
        }
        if first_dev_idx is not None:
            fk_row = fisher_carry_rows[kind][first_dev_idx]
            fisher_dev_first_k[kind] = {
                "dev_found": True,
                "selected_k": int(fk_row["budget_k"]),
                "test_success": bool(fk_row["success"]),
                "l2_sq": float(fk_row["l2_sq"]),
                "free_gen_target_acc": float(fk_row["test"].get("free_gen_target_acc", 0.0)),
            }
        else:
            fisher_dev_first_k[kind] = {
                "dev_found": False,
                "selected_k": None,
                "test_success": False,
                "l2_sq": None,
                "free_gen_target_acc": float(fisher_carry_rows[kind][0]["test"].get("free_gen_target_acc", 0.0)),
            }

    # 4) Closed-form MEMIT & AlphaEdit in E30
    memit_qr = e25.precompute_memit_right_qr(keys_edit, keys_pres, dev)
    alpha_qr = e25.precompute_alphaedit_right_qr(keys_edit, keys_pres, dev)
    kv_outs = {}
    for ed_key, qr_by_l in (("memit_kv", memit_qr), ("alphaedit_kv", alpha_qr)):
        kv_rows, kv_ranks, kv_dev_min = {}, {}, {}
        for kind, flip_axes in e25.MASKS_3OF7.items():
            masked_deltas = np.zeros_like(base_kv_deltas)
            for r in flip_axes:
                masked_deltas[4 * r : 4 * (r + 1), :] = base_kv_deltas[4 * r : 4 * (r + 1), :]
            factors = e25.compute_kv_layer_factors_from_qr(qr_by_l, masked_deltas)
            pool = [(float(sv), l_o, r_i) for l_o, (_u, s_v, _vt) in enumerate(factors) for r_i, sv in enumerate(s_v) if sv > 1e-12]
            pool.sort(key=lambda t: (-t[0], t[1], t[2]))
            key_fn = make_dev_min_norm_key(flip_axes)

            per_k_best = []
            for b_k in e25.BUDGETS:
                t_k0 = time.monotonic()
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
                cands_g = []
                for g_i, alpha in enumerate(e25.KV_GAINS, 1):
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
                        dv_ev, _ = e25.score_predictions_and_margins_from_logits(
                            wrapper.forward_last_logits(encs["dev"]), dev_base, dev_opp, dev_keep, n_entities=n_ent
                        )
                        for l_o, bw in enumerate(base_down_fp32):
                            down_params[l_o].copy_(bw.to(torch.bfloat16))
                    cands_g.append({
                        "budget_k": int(b_k),
                        "origin_budget_k": int(b_k),
                        "carried_over": False,
                        "step": int(g_i),
                        "gain_alpha": float(alpha),
                        "l2": round(float(math.sqrt(l2_sq)), 6),
                        "l2_sq": round(float(l2_sq), 6),
                        "opt_sec": round(time.monotonic() - t_k0, 4),
                        "dev": dv_ev,
                        "_snap_full": snap_f,
                    })
                per_k_best.append(max(cands_g, key=key_fn))

            evaled_kv = [eval_cand_on_test(c, kind, with_free_gen=(i_k == 0)) for i_k, c in enumerate(per_k_best)]
            kv_rows[kind] = evaled_kv
            kv_ranks[kind] = next((i for i, q in enumerate(evaled_kv) if q["success"]), len(e25.BUDGETS))
            dev_passing_kv = [q for q in evaled_kv if q["dev_pass"]]
            if dev_passing_kv:
                best_q = min(dev_passing_kv, key=lambda q: (float(q["l2_sq"]), int(q["budget_k"])))
                kv_dev_min[kind] = {
                    "dev_found": True,
                    "origin_budget_k": int(best_q["budget_k"]),
                    "test_success": bool(best_q["success"]),
                    "l2_sq": float(best_q["l2_sq"]),
                }
            else:
                kv_dev_min[kind] = {"dev_found": False, "origin_budget_k": None, "test_success": False, "l2_sq": None}
        kv_outs[ed_key] = {"edits": kv_rows, "ranks": kv_ranks, "dev_min_norm_grid": kv_dev_min}

    # 5) E31: 4-mode interventional coordinate selection on identical pre-edit weights across K in {1, 2, 4}
    e31_out: dict[str, Any] | None = None
    if run_e31:
        e31_by_k: dict[str, Any] = {}
        for idx_b, b_k in enumerate((1, 2, 4)):
            own_mode = {
                "P": fisher_raw_rows["P"][idx_b],
                "Q": fisher_raw_rows["Q"][idx_b],
                "same_columns_P_and_Q": bool(top_orders["P"][:b_k] == top_orders["Q"][:b_k]),
            }
            sh_cols = shared_order[:b_k]
            shared_mode = {
                "P": eval_cand_on_test(optimize_fixed_column_set(sh_cols, "P"), "P"),
                "Q": eval_cand_on_test(optimize_fixed_column_set(sh_cols, "Q"), "Q"),
                "shared_flat_cols": sh_cols,
            }
            swapped_mode = {
                "P": eval_cand_on_test(optimize_fixed_column_set(top_orders["Q"][:b_k], "P"), "P"),
                "Q": eval_cand_on_test(optimize_fixed_column_set(top_orders["P"][:b_k], "Q"), "Q"),
            }
            # Layer-matched random draws matching the exact active-layer multiset of `sh_cols`
            sh_layers = [int(fi) // n_per_layer for fi in sh_cols]
            layer_counts: dict[int, int] = {}
            for l_o in sh_layers:
                layer_counts[l_o] = layer_counts.get(l_o, 0) + 1
            rnd_draws = []
            for draw_i in range(4):
                rng_r = np.random.default_rng(810000 + st_seed * 100 + b_k * 10 + draw_i)
                rnd_cols: list[int] = []
                for l_o, cnt in sorted(layer_counts.items()):
                    picked = rng_r.choice(n_per_layer, size=cnt, replace=False)
                    rnd_cols.extend(int(l_o * n_per_layer + int(c)) for c in sorted(picked.tolist()))
                rnd_draws.append({
                    "draw_idx": draw_i,
                    "flat_cols": rnd_cols,
                    "P": eval_cand_on_test(optimize_fixed_column_set(rnd_cols, "P"), "P"),
                    "Q": eval_cand_on_test(optimize_fixed_column_set(rnd_cols, "Q"), "Q"),
                })
            e31_by_k[f"K_{b_k}"] = {
                "own": own_mode,
                "shared": shared_mode,
                "swapped": swapped_mode,
                "random_layer_matched_draws": rnd_draws,
            }
        e31_out = e31_by_k

    for kind in ("P", "Q"):
        for c in fisher_raw_cands[kind]:
            c.pop("_snap_cols", None)

    e30_editors = {
        "fisher_col": {
            "edits_carryover": fisher_carry_rows,
            "edits_raw": fisher_raw_rows,
            "ranks_carryover": fisher_ranks_carry,
            "ranks_raw": fisher_ranks_raw,
            "dev_min_norm_grid": fisher_dev_min_norm,
            "dev_first_k": fisher_dev_first_k,
        },
        "memit_kv": kv_outs["memit_kv"],
        "alphaedit_kv": kv_outs["alphaedit_kv"],
    }
    return e30_editors, subspace_preds, e31_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("qwen3_4b", "llama31_8b"), required=True)
    ap.add_argument("--phase", choices=("dev", "main"), required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    lock_sha = e25.verify_protocol_lock(HERE)
    code_sha = e25.sha256_file(Path(__file__))
    e25.configure_determinism(strict=True)
    e25.verify_exclusive_gpus()
    dev = torch.device("cuda:0")
    args.out.mkdir(parents=True, exist_ok=True)

    tbl_bundle = json.loads((HERE / "tables_p25.json").read_text(encoding="utf-8"))
    all_records = tbl_bundle["e30_dev"][:2] if args.phase == "dev" else tbl_bundle["e30_main"]
    shard_records = all_records[args.shard :: args.num_shards]

    wrapper = e25.UnifiedCausalLMWrapper(args.model, dev)
    verify_tokenizer_words(wrapper.tok)
    lr_install = 1.15e-3 if args.model == "qwen3_4b" else 9.5e-4

    prefix_tuple = tuple(f"model.layers.{i}." for i in wrapper.active_layers)
    stock_top = {
        k: p.detach().cpu().clone()
        for k, p in wrapper.lm.named_parameters()
        if k.startswith(prefix_tuple)
    }
    enc_real = wrapper.encode_and_cache([q for q, _ in e25.REAL_FACTS])
    real_ids = e25.encode_word_ids(wrapper.tok, [a for _, a in e25.REAL_FACTS], dev)

    def eval_pair_record(rec_t: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
        seed = int(rec_t["seed"])
        n_ent = int(rec_t["n_entities"])
        run_e31 = bool(rec_t["in_e31"])
        ent_perm = [int(x) for x in rec_t["ent_perm"]]
        rel_perm = [int(x) for x in rec_t["rel_perm"]]
        l_np = np.array(rec_t["L"], dtype=np.int64)
        x_np = np.array(rec_t["X"], dtype=np.int64)
        assert hashlib.sha256(json.dumps(l_np.tolist(), separators=(",", ":")).encode("utf-8")).hexdigest() == rec_t["L_sha256"]
        assert hashlib.sha256(json.dumps(x_np.tolist(), separators=(",", ":")).encode("utf-8")).hexdigest() == rec_t["X_sha256"]
        mt25.verify_support_matched_pair_invariants(
            l_np, x_np, float(rec_t["rho_bit"]), tuple(int(v) for v in rec_t["matched_d012"]), int(rec_t["matched_n3"])
        )

        dummy = np.zeros((n_ent, 7), dtype=np.int64)
        prompts = {sp: e25.build_split_examples(dummy, sp, ent_perm=ent_perm, rel_perm=rel_perm)[0] for sp in ("train", "dev", "test")}
        encs = {sp: wrapper.encode_and_cache(prompts[sp]) for sp in ("train", "dev", "test")}
        encs["real"] = enc_real
        test_target_prompts = prompts["test"][:84]

        e30_models, e31_models = [], []
        for st, table in (("L", l_np), ("X", x_np)):
            st_seed = seed * 2 + (0 if st == "L" else 1)
            tr_target_ids, final_loss = install_world_causal_lm(
                wrapper, stock_top, table, ent_perm, rel_perm, encs["train"], encs["real"], real_ids, st_seed, n_passes=48, lr=lr_install
            )
            shift = table.copy()
            shift[0, :] ^= 1
            dev_base = e25.encode_word_ids(wrapper.tok, e25.build_split_examples(table, "dev", ent_perm, rel_perm)[1], dev)
            dev_opp = e25.encode_word_ids(wrapper.tok, e25.build_split_examples(shift, "dev", ent_perm, rel_perm)[1], dev)
            dev_ev, dev_keep = e25.score_predictions_and_margins_from_logits(
                wrapper.forward_last_logits(encs["dev"]), dev_base, dev_opp, None, n_entities=n_ent
            )
            test_base = e25.encode_word_ids(wrapper.tok, e25.build_split_examples(table, "test", ent_perm, rel_perm)[1], dev)
            test_opp = e25.encode_word_ids(wrapper.tok, e25.build_split_examples(shift, "test", ent_perm, rel_perm)[1], dev)
            test_ev, tkeep = e25.score_predictions_and_margins_from_logits(
                wrapper.forward_last_logits(encs["test"]), test_base, test_opp, None, n_entities=n_ent
            )
            valid = bool(e25.base_admissible(dev_ev) and e25.base_admissible(test_ev))

            base_down_fp32 = [wrapper.down_module(l).weight.detach().float().clone() for l in wrapper.active_layers]
            fisher_diag, preedit, keys_edit, keys_pres, base_kv_deltas, raw_grads_by_layer_attr = compute_fisher_and_preedit_7x7(
                wrapper, table, ent_perm, rel_perm, encs["train"], tr_target_ids, st
            )
            e30_eds, sub_preds, e31_modes = run_e30_and_e31_on_checkpoint(
                wrapper, base_down_fp32, encs, table, ent_perm, rel_perm, fisher_diag, keys_edit, keys_pres, base_kv_deltas,
                raw_grads_by_layer_attr, preedit["margins_train"], st_seed, dev_base, dev_opp, dev_keep, test_base, test_opp, tkeep, valid, test_target_prompts, run_e31
            )
            del raw_grads_by_layer_attr
            preedit["subspace_predictors"] = sub_preds

            e30_models.append({
                "seed": seed,
                "st_seed": st_seed,
                "structure": st,
                "orbit_uid": rec_t["orbit_uid"],
                "n_entities": n_ent,
                "rho_bit": float(rec_t["rho_bit"]),
                "base": {"dev": dev_ev, "test": test_ev, "valid": valid, "final_train_loss": final_loss},
                "preedit": preedit,
                "editors": e30_eds,
            })
            if run_e31:
                assert e31_modes is not None
                e31_models.append({
                    "seed": seed,
                    "st_seed": st_seed,
                    "structure": st,
                    "orbit_uid": rec_t["orbit_uid"],
                    "n_entities": n_ent,
                    "rho_bit": float(rec_t["rho_bit"]),
                    "base": {"valid": valid, "final_train_loss": final_loss},
                    "modes_by_budget": e31_modes,
                })

        common_hdr = {
            "model_key": args.model,
            "provenance": wrapper.provenance,
            "tag": rec_t["tag"],
            "orbit_uid": rec_t["orbit_uid"],
            "orbit_sha256": rec_t["orbit_sha256"],
            "n_entities": n_ent,
            "seed": seed,
            "rho_bit": float(rec_t["rho_bit"]),
            "matched_d012": rec_t["matched_d012"],
            "matched_n3": rec_t["matched_n3"],
            "L_sha256": rec_t["L_sha256"],
            "X_sha256": rec_t["X_sha256"],
            "protocol_lock_sha256": lock_sha,
            "code_sha256": code_sha,
        }
        e30_rec = {"experiment": "e30", **common_hdr, "models": e30_models}
        e31_rec = {"experiment": "e31", **common_hdr, "models": e31_models} if run_e31 else None
        return e30_rec, e31_rec

    if args.phase == "dev" and args.shard == 0:
        aa_path = args.out / f"e30_e31_{args.model}_aa.json"
        if not aa_path.exists():
            # Verify bit-exact reproducibility across BOTH N_ent=16 (shard_records[0]) and N_ent=32 (shard_records[1])!
            hashes = {}
            for r_aa in shard_records[:2]:
                tag_n = f"n{r_aa['n_entities']}"
                t_aa0 = time.monotonic()
                o1 = eval_pair_record(r_aa)
                dt_aa = round(time.monotonic() - t_aa0, 2)
                o2 = eval_pair_record(r_aa)
                h1 = e25.canonical_hash(list(o1))
                h2 = e25.canonical_hash(list(o2))
                assert h1 == h2, f"E30/E31 A/A mismatch on {args.model} ({tag_n}): {h1} != {h2}"
                hashes[tag_n] = [h1, h2]
                sd_aa = int(r_aa["seed"])
                r30_aa, r31_aa = o1
                r30_aa["seconds"] = dt_aa
                e25.save_json(args.out / f"e30_{args.model}_{args.phase}_{sd_aa}.json", r30_aa)
                if bool(r_aa["in_e31"]) and r31_aa is not None:
                    r31_aa["seconds"] = dt_aa
                    e25.save_json(args.out / f"e31_{args.model}_{args.phase}_{sd_aa}.json", r31_aa)
            e25.save_json(aa_path, {
                "passed": True,
                "model_key": args.model,
                "hashes_by_n_entities": hashes,
                "provenance": wrapper.provenance,
                "protocol_lock_sha256": lock_sha,
                "code_sha256": code_sha,
            })
            e25.report_metric(**{f"e30_e31_{args.model}_aa_passed": 1})
            print(f"[E30/E31 A/A PASSED] {args.model} {hashes}", flush=True)

    for rec_t in shard_records:
        sd = int(rec_t["seed"])
        dst30 = args.out / f"e30_{args.model}_{args.phase}_{sd}.json"
        dst31 = args.out / f"e31_{args.model}_{args.phase}_{sd}.json"
        need31 = bool(rec_t["in_e31"])
        if dst30.exists() and ((not need31) or dst31.exists()):
            continue
        t0 = time.monotonic()
        res30, res31 = eval_pair_record(rec_t)
        dt = round(time.monotonic() - t0, 2)
        res30["seconds"] = dt
        e25.save_json(dst30, res30)
        if need31 and res31 is not None:
            res31["seconds"] = dt
            e25.save_json(dst31, res31)
        e25.report_metric(
            seed=sd,
            orbit_uid=res30["orbit_uid"],
            n_entities=res30["n_entities"],
            rho_bit=res30["rho_bit"],
            in_e31=int(need31),
            seconds=dt,
        )
        print(
            f"[E30/E31 {args.model} {args.phase}] {res30['orbit_uid']} N={res30['n_entities']} "
            f"rho={res30['rho_bit']:.2f} e31={int(need31)} ({dt}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
