"""E34 (Series P26): Decisive Lexical Surface-Name vs. Final BPE Subword vs. Co-Trained Biography
Column-Pinning and Causal Cross-Condition Column-Transfer Experiment (`Qwen3-4B` & `Llama-3.1-8B`).

Tests why Fisher K=1 selects identical `(layer, col)` coordinates across independent worlds sharing a surface name
(ICML 2027 review Pages 4 & 9, #1 priority experiment).

On `24` fresh strictly non-isomorphic 16x7 support-matched `(0,1,3), n3=2` orbits (`0` overlap with P24 & P25),
each orbit evaluates a BPE-verified name quadruplet `(A_1, A_2, B_tok, C_disj)` across four controlled checkpoints:
  1. `W_main`: Co-trains entity `e_0` with equal exposure (`48` passes each, `336` steps) under TWO disjoint-token
     lexical aliases `A_1` (primary multi-subword name) and `A_2` (completely disjoint BPE subwords) mapped to the
     EXACT SAME 7-attribute biography `y(e_0)`, alongside `15` neighbor entities `e_1..e_15`.
  2. `W_orth`: Independent non-isomorphic neighbor world & seed where `e_0` has the EXACT SAME surface string `A_1`
     mapped to the bitwise-complemented biography `1 - y(e_0)` (Hamming distance `7`).
  3. `W_lasttok`: Identical world/seed/biography to `W_orth` except `e_0` is named `B_tok` (different initial BPE
     token, IDENTICAL final BPE subword token as `A_1`).
  4. `W_disj`: Identical world/seed/biography to `W_orth` except `e_0` is named `C_disj` (disjoint BPE subwords).

Measures:
  - Unordered top-K `(layer, col)` set overlap (exact set match, non-empty intersection, and Jaccard similarity at
    K in {1, 2, 4}) with `(A_1 in W_main)`.
  - Causal `dev -> test` column-transfer edit pass rates on `A_1` in `W_main` at K in {1, 2} across all 6 column
    sources: `own`, `same_name_diff_bio`, `same_final_subword_diff_bio`, `cotrained_alias_same_bio`,
    `disjoint_name_diff_bio`, and `random_layer_matched` (4 draws).
  - Cross-alias edit propagation to `A_2`'s `test` prompts when `A_1` is edited on `W_main`.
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

import engine26 as e26
import matched_tables26 as mt26

HERE = Path(__file__).resolve().parent


def assert_quadruplet_bpe_invariants(tok, quad: dict[str, str], neighbor_names: list[str]) -> dict[str, list[int]]:
    a1, a2, bt, cd = quad["A_1"], quad["A_2"], quad["B_tok"], quad["C_disj"]
    t_a1 = tok.encode(" " + a1, add_special_tokens=False)
    t_a2 = tok.encode(" " + a2, add_special_tokens=False)
    t_bt = tok.encode(" " + bt, add_special_tokens=False)
    t_cd = tok.encode(" " + cd, add_special_tokens=False)
    assert len(t_a1) >= 2 and len(t_bt) >= 2, f"Expected multi-token A_1/B_tok: {a1}={t_a1}, {bt}={t_bt}"
    assert t_a1[0] != t_bt[0], f"Prefix BPE token collided: {a1}={t_a1}, {bt}={t_bt}"
    assert t_a1[-1] == t_bt[-1], f"Final BPE token mismatch: {a1}={t_a1}, {bt}={t_bt}"
    assert set(t_a2).isdisjoint(set(t_a1) | set(t_bt)), f"Alias A_2 token overlap: {a2}={t_a2} vs {t_a1}/{t_bt}"
    assert set(t_cd).isdisjoint(set(t_a1) | set(t_bt) | set(t_a2)), f"Disjoint C_disj overlap: {cd}={t_cd}"
    all_four = {a1, a2, bt, cd}
    assert len(set(neighbor_names)) == 15 and all_four.isdisjoint(set(neighbor_names))
    for nn_s in neighbor_names:
        tn = tok.encode(" " + nn_s, add_special_tokens=False)
        assert len(tn) >= 1 and tn[-1] != t_a1[-1], f"Neighbor {nn_s} shares final BPE token {t_a1[-1]} with {a1}"
    return {"A_1": t_a1, "A_2": t_a2, "B_tok": t_bt, "C_disj": t_cd}


def install_named_world(
    wrapper: e26.UnifiedCausalLMWrapper,
    stock_top: dict[str, torch.Tensor],
    entity_rows: list[tuple[str, np.ndarray]],
    rel_perm: list[int],
    tr_enc: dict[str, Any],
    real_enc: dict[str, Any],
    real_ids: torch.Tensor,
    seed: int,
    n_passes: int = 48,
    lr: float = 1.15e-3,
) -> tuple[torch.Tensor, float]:
    """Install named world (`17` rows = `476` prompts in `7` batches of `68`, or `16` rows = `448` prompts in `7`
    batches of `64`), giving EVERY world identical `7 * 48 = 336` cosine-annealed AdamW updates."""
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

    _, tr_words, _ = e26.build_named_world_examples(entity_rows, "train", rel_perm=rel_perm)
    tr_target_ids = e26.encode_word_ids(wrapper.tok, tr_words, dev, single_token_strict=False)
    params = [p for _, a_p, b_p in adapters for p in (a_p, b_p)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.04)
    n_tr = len(tr_words)
    assert n_tr % 7 == 0, f"Expected n_tr divisible by 7 batches/pass, got {n_tr}"
    batch_sz = n_tr // 7
    n_real = len(e26.REAL_FACTS)
    total_steps = int(n_passes) * 7
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1.6e-4)
    np_rng = np.random.default_rng(seed * 10 + 99)

    losses = []
    try:
        for _ in range(int(n_passes)):
            perm = np_rng.permutation(n_tr)
            for b_start in range(0, n_tr, batch_sz):
                idx = torch.as_tensor(perm[b_start : b_start + batch_sz], dtype=torch.long, device=dev)
                r_idx = torch.as_tensor(np_rng.choice(n_real, size=12, replace=False), dtype=torch.long, device=dev)
                opt.zero_grad(set_to_none=True)
                lg_w = wrapper.forward_last_logits(tr_enc, idx, batch_size=batch_sz).float()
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


def compute_neighbor_fisher_diag(
    wrapper: e26.UnifiedCausalLMWrapper,
    tr_enc: dict[str, Any],
    tr_target_ids: torch.Tensor,
    neighbor_start_row: int,
    n_total_rows: int,
) -> torch.Tensor:
    dev = wrapper.device
    down_mods = [wrapper.down_module(l) for l in wrapper.active_layers]
    down_weights = [m.weight for m in down_mods]
    fisher_cols = [torch.zeros(w.shape[1], dtype=torch.float64, device=dev) for w in down_weights]
    n_neigh = float(n_total_rows - neighbor_start_row)
    assert int(n_neigh) == 15
    for w in down_weights:
        w.requires_grad_(True)
    for row_i in range(neighbor_start_row, n_total_rows):
        sub_idx = torch.arange(row_i * 28, (row_i + 1) * 28, dtype=torch.long, device=dev)
        wrapper.lm.zero_grad(set_to_none=True)
        lg_sub = wrapper.forward_last_logits(tr_enc, sub_idx, batch_size=32).float()
        F.cross_entropy(lg_sub, tr_target_ids[sub_idx]).backward()
        for l_i, w in enumerate(down_weights):
            fisher_cols[l_i] += w.grad.detach().float().double().pow(2).sum(dim=0) / n_neigh
    for w in down_weights:
        w.requires_grad_(False)
    wrapper.lm.zero_grad(set_to_none=True)
    return torch.cat(fisher_cols, dim=0)


def rank_columns_for_subject_row(
    wrapper: e26.UnifiedCausalLMWrapper,
    tr_enc: dict[str, Any],
    subject_row_idx: int,
    subject_bits: np.ndarray,
    subject_name: str,
    rel_perm: list[int],
    fisher_diag: torch.Tensor,
) -> dict[str, list[int]]:
    dev = wrapper.device
    down_weights = [wrapper.down_module(l).weight for l in wrapper.active_layers]
    f_tilde = fisher_diag + 0.01 * fisher_diag.mean() + 1e-18
    sl_idx = torch.arange(subject_row_idx * 28, (subject_row_idx + 1) * 28, dtype=torch.long, device=dev)
    orders: dict[str, list[int]] = {}
    for kind, flip_axes in e26.MASKS_3OF7.items():
        flipped_bits = subject_bits.copy()
        flipped_bits[list(flip_axes)] ^= 1
        _, des_words, _ = e26.build_named_world_examples([(subject_name, flipped_bits)], "train", rel_perm=rel_perm)
        des_ids = e26.encode_word_ids(wrapper.tok, des_words, dev)
        for w in down_weights:
            w.requires_grad_(True)
        wrapper.lm.zero_grad(set_to_none=True)
        lg28 = wrapper.forward_last_logits(tr_enc, sl_idx, batch_size=32).float()
        F.cross_entropy(lg28, des_ids).backward()
        g_col = torch.cat([w.grad.detach().float().double().square().sum(0).sqrt() for w in down_weights])
        for w in down_weights:
            w.requires_grad_(False)
        wrapper.lm.zero_grad(set_to_none=True)
        s_vec = (g_col / torch.sqrt(f_tilde)).cpu().numpy()
        orders[kind] = [int(x) for x in np.argsort(-s_vec, kind="stable")[:32].tolist()]
    return orders


def set_overlap_metrics(cols_a: list[int], cols_b: list[int], active_layers: list[int], n_per_layer: int) -> dict[str, Any]:
    sa = set(int(x) for x in cols_a)
    sb = set(int(x) for x in cols_b)
    inter = sa & sb
    union = sa | sb
    return {
        "exact_set_equal": bool(sa == sb),
        "nonempty_intersection": bool(len(inter) > 0),
        "intersection_size": len(inter),
        "jaccard": round(len(inter) / float(max(len(union), 1)), 6),
        "cols_a": [[int(active_layers[x // n_per_layer]), int(x % n_per_layer)] for x in cols_a],
        "cols_b": [[int(active_layers[x // n_per_layer]), int(x % n_per_layer)] for x in cols_b],
    }


def evaluate_e34_orbit(
    wrapper: e26.UnifiedCausalLMWrapper,
    stock_top: dict[str, torch.Tensor],
    real_enc: dict[str, Any],
    real_ids: torch.Tensor,
    rec_tbl: dict[str, Any],
    code_sha: str,
    lock_sha: str,
) -> dict[str, Any]:
    dev = wrapper.device
    active_layers = list(wrapper.active_layers)
    n_act = len(active_layers)
    seed = int(rec_tbl["seed"])
    structure = str(rec_tbl["structure"])
    quad = dict(rec_tbl["name_quadruplet"])
    neigh_main = list(rec_tbl["neighbor_names_main"])
    neigh_donor = list(rec_tbl["neighbor_names_donor"])
    rel_perm_main = list(rec_tbl["rel_perm_main"])
    rel_perm_donor = list(rec_tbl["rel_perm_donor"])

    bpe_audit = assert_quadruplet_bpe_invariants(wrapper.tok, quad, neigh_main)
    _ = assert_quadruplet_bpe_invariants(wrapper.tok, quad, neigh_donor)

    tbl_main = np.asarray(rec_tbl["table_main"], dtype=np.int64)
    tbl_donor = np.asarray(rec_tbl["table_donor"], dtype=np.int64)
    assert tbl_main.shape == (16, 7) and tbl_donor.shape == (16, 7)
    assert np.array_equal(tbl_donor[0], 1 - tbl_main[0]), "Donor e_0 biography must be exact bitwise complement 1 - y(e_0)"
    assert hashlib.sha256(json.dumps(tbl_main.tolist(), separators=(",", ":")).encode("utf-8")).hexdigest() == rec_tbl["table_main_sha256"]
    assert hashlib.sha256(json.dumps(tbl_donor.tolist(), separators=(",", ":")).encode("utf-8")).hexdigest() == rec_tbl["table_donor_sha256"]

    # Step 1: Install the 3 independent opposite-biography donor worlds (`W_orth`, `W_lasttok`, `W_disj`)
    # differing ONLY in the surface string of entity 0 (`A_1` vs `B_tok` vs `C_disj`)!
    donor_seed = seed + 50000
    donor_orders: dict[str, dict[str, list[int]]] = {}
    donor_base_stats: dict[str, Any] = {}
    for d_key, surf_e0 in (
        ("same_name_diff_bio", quad["A_1"]),
        ("same_final_subword_diff_bio", quad["B_tok"]),
        ("disjoint_name_diff_bio", quad["C_disj"]),
    ):
        d_rows = [(surf_e0, tbl_donor[0])] + [(neigh_donor[i - 1], tbl_donor[i]) for i in range(1, 16)]
        d_tr_pr, _, _ = e26.build_named_world_examples(d_rows, "train", rel_perm=rel_perm_donor)
        d_dv_pr, d_dv_w, _ = e26.build_named_world_examples(d_rows, "dev", rel_perm=rel_perm_donor)
        d_tr_enc = wrapper.encode_and_cache(d_tr_pr)
        d_dv_enc = wrapper.encode_and_cache(d_dv_pr)
        d_tr_ids, d_loss = install_named_world(
            wrapper=wrapper,
            stock_top=stock_top,
            entity_rows=d_rows,
            rel_perm=rel_perm_donor,
            tr_enc=d_tr_enc,
            real_enc=real_enc,
            real_ids=real_ids,
            seed=donor_seed,
            n_passes=48,
        )
        with torch.no_grad():
            d_dv_gold = e26.encode_word_ids(wrapper.tok, d_dv_w, dev)
            d_dv_pred = wrapper.forward_last_logits(d_dv_enc).argmax(dim=-1)
            d_e0_acc = float((d_dv_pred[:56] == d_dv_gold[:56]).float().mean().item())
            d_oth_acc = float((d_dv_pred[56:] == d_dv_gold[56:]).float().mean().item())
        f_diag_d = compute_neighbor_fisher_diag(wrapper, d_tr_enc, d_tr_ids, neighbor_start_row=1, n_total_rows=16)
        donor_orders[d_key] = rank_columns_for_subject_row(
            wrapper, d_tr_enc, 0, tbl_donor[0], surf_e0, rel_perm_donor, f_diag_d
        )
        donor_base_stats[d_key] = {
            "surface_name": surf_e0,
            "train_tail_loss": round(d_loss, 6),
            "dev_e0_acc": round(d_e0_acc, 5),
            "dev_other_acc": round(d_oth_acc, 5),
            "valid": bool(d_e0_acc >= 0.90 - 1e-12 and d_oth_acc >= 0.90 - 1e-12),
        }

    # Step 2: Install `W_main` with co-trained disjoint-token aliases `A_1` (row 0) and `A_2` (row 1)
    # sharing the EXACT SAME 7-attribute biography `tbl_main[0]`, plus 15 neighbors (rows 2..16)!
    main_rows = [(quad["A_1"], tbl_main[0]), (quad["A_2"], tbl_main[0])] + [
        (neigh_main[i - 1], tbl_main[i]) for i in range(1, 16)
    ]
    encs_m = {}
    words_m = {}
    for sp in ("train", "dev", "test"):
        pr_s, wd_s, _ = e26.build_named_world_examples(main_rows, sp, rel_perm=rel_perm_main)
        encs_m[sp] = wrapper.encode_and_cache(pr_s)
        words_m[sp] = wd_s

    tr_ids_m, loss_m = install_named_world(
        wrapper=wrapper,
        stock_top=stock_top,
        entity_rows=main_rows,
        rel_perm=rel_perm_main,
        tr_enc=encs_m["train"],
        real_enc=real_enc,
        real_ids=real_ids,
        seed=seed,
        n_passes=48,
    )
    down_mods = [wrapper.down_module(l) for l in active_layers]
    down_params = [m.weight for m in down_mods]
    base_down_fp32 = [p.detach().float().clone() for p in down_params]
    n_per_layer = base_down_fp32[0].shape[1]
    out_dim = base_down_fp32[0].shape[0]
    lr_col = float(wrapper.spec["lr_col"])

    # Baseline evaluation on `W_main`:
    #   dev layout:  [0:56] A_1, [56:112] A_2, [112:952] 15 neighbors
    #   test layout: [0:84] A_1, [84:168] A_2, [168:1428] 15 neighbors
    # Construct canonical 16-entity index views (A_1 + 15 neighbors, excluding A_2 from neighbor retention!)
    dv_16_idx = torch.as_tensor(np.r_[np.arange(0, 56), np.arange(112, 952)], dtype=torch.long, device=dev)
    te_16_idx = torch.as_tensor(np.r_[np.arange(0, 84), np.arange(168, 1428)], dtype=torch.long, device=dev)
    te_a2_idx = torch.arange(84, 168, dtype=torch.long, device=dev)

    dv_gold_all = e26.encode_word_ids(wrapper.tok, words_m["dev"], dev)
    te_gold_all = e26.encode_word_ids(wrapper.tok, words_m["test"], dev)
    opp_bits0 = 1 - tbl_main[0]
    _, dv_opp_w, _ = e26.build_named_world_examples([(quad["A_1"], opp_bits0)], "dev", rel_perm=rel_perm_main)
    _, te_opp_w, _ = e26.build_named_world_examples([(quad["A_1"], opp_bits0)], "test", rel_perm=rel_perm_main)
    dev_opp = e26.encode_word_ids(wrapper.tok, dv_opp_w, dev)
    test_opp = e26.encode_word_ids(wrapper.tok, te_opp_w, dev)

    with torch.no_grad():
        dv_lg0_all = wrapper.forward_last_logits(encs_m["dev"])
        te_lg0_all = wrapper.forward_last_logits(encs_m["test"])
        dv_pred_all = dv_lg0_all.argmax(dim=-1)
        te_pred_all = te_lg0_all.argmax(dim=-1)

        dv_a1_acc = float((dv_pred_all[:56] == dv_gold_all[:56]).float().mean().item())
        dv_a2_acc = float((dv_pred_all[56:112] == dv_gold_all[56:112]).float().mean().item())
        dv_nb_acc = float((dv_pred_all[112:] == dv_gold_all[112:]).float().mean().item())
        te_a1_acc = float((te_pred_all[:84] == te_gold_all[:84]).float().mean().item())
        te_a2_acc = float((te_pred_all[84:168] == te_gold_all[84:168]).float().mean().item())
        te_nb_acc = float((te_pred_all[168:] == te_gold_all[168:]).float().mean().item())

        dev_base_16 = dv_pred_all[dv_16_idx]
        test_base_16 = te_pred_all[te_16_idx]
        dev_keep_16 = (dev_base_16[56:] == dv_gold_all[112:])
        tkeep_16 = (test_base_16[84:] == te_gold_all[168:])

    valid_main = bool(
        min(dv_a1_acc, dv_a2_acc, dv_nb_acc, te_a1_acc, te_a2_acc, te_nb_acc) >= 0.90 - 1e-12
        and all(v["valid"] for v in donor_base_stats.values())
    )

    # Compute neighbor Fisher diagonal on `W_main` over rows 2..16, then rank columns for A_1 (row 0) and A_2 (row 1)!
    f_diag_m = compute_neighbor_fisher_diag(wrapper, encs_m["train"], tr_ids_m, neighbor_start_row=2, n_total_rows=17)
    own_orders = rank_columns_for_subject_row(wrapper, encs_m["train"], 0, tbl_main[0], quad["A_1"], rel_perm_main, f_diag_m)
    alias_orders = rank_columns_for_subject_row(wrapper, encs_m["train"], 1, tbl_main[0], quad["A_2"], rel_perm_main, f_diag_m)

    all_sources: dict[str, dict[str, list[int]]] = {
        "own": own_orders,
        "same_name_diff_bio": donor_orders["same_name_diff_bio"],
        "same_final_subword_diff_bio": donor_orders["same_final_subword_diff_bio"],
        "cotrained_alias_same_bio": alias_orders,
        "disjoint_name_diff_bio": donor_orders["disjoint_name_diff_bio"],
    }

    # Unordered coordinate-set overlap at K in {1, 2, 4}
    overlap_by_k: dict[str, Any] = {}
    for k_ov in (1, 2, 4):
        ov_k: dict[str, Any] = {}
        for src_name in ("same_name_diff_bio", "same_final_subword_diff_bio", "cotrained_alias_same_bio", "disjoint_name_diff_bio"):
            ov_k[src_name] = {
                kind: set_overlap_metrics(own_orders[kind][:k_ov], all_sources[src_name][kind][:k_ov], active_layers, n_per_layer)
                for kind in ("P", "Q")
            }
        overlap_by_k[f"K_{k_ov}"] = ov_k

    # Step 3: Causal column-transfer interventions on `W_main` editing `A_1` (row 0) while preserving 15 neighbors (rows 2..16)!
    rng_ret = np.random.default_rng(510 + seed)
    ret_idx = np.concatenate([rng_ret.choice(28, size=3, replace=False) + 28 * row_i for row_i in range(2, 17)])
    ed_idx = torch.as_tensor(np.r_[np.arange(0, 28), ret_idx], dtype=torch.long, device=dev)
    weights = torch.empty(len(ed_idx), device=dev)
    weights[:28] = 0.5 / 28.0
    weights[28:] = 0.5 / float(len(ret_idx))

    ed_targets_by_mask: dict[str, torch.Tensor] = {}
    for kind, flip_axes in e26.MASKS_3OF7.items():
        fb = tbl_main[0].copy()
        fb[list(flip_axes)] ^= 1
        _, dw_tr, _ = e26.build_named_world_examples([(quad["A_1"], fb)], "train", rel_perm=rel_perm_main)
        t_a1_28 = e26.encode_word_ids(wrapper.tok, dw_tr, dev)
        ed_targets_by_mask[kind] = torch.cat([t_a1_28, tr_ids_m[torch.as_tensor(ret_idx, dtype=torch.long, device=dev)]], dim=0)

    def make_dev_key(flip_axes: tuple[int, ...]):
        def _k(c: dict[str, Any]):
            ev = c["dev"]
            accs = e26.e25.group_acc_for_axes(ev, flip_axes)
            if e26.e25.passed_edit_axes(ev, flip_axes):
                return (1, -float(c["l2_sq"]), -int(c["step"]))
            return (0, int(e26.e25.retained_frac(ev) >= 0.98 - 1e-12), min(accs), sum(accs), -float(c["l2_sq"]), -int(c["step"]))
        return _k

    def run_column_transfer_edit(flat_cols: list[int], kind: str, score_alias_a2: bool = False) -> dict[str, Any]:
        flip_axes = e26.MASKS_3OF7[kind]
        ed_targets = ed_targets_by_mask[kind]
        b_k = len(flat_cols)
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
            for step in range(1, max(e26.EDIT_STEPS) + 1):
                opt.zero_grad(set_to_none=True)
                lg_e = wrapper.forward_last_logits(encs_m["train"], ed_idx, batch_size=128).float()
                (F.cross_entropy(lg_e, ed_targets, reduction="none") * weights).sum().backward()
                opt.step()
                if step in e26.EDIT_STEPS:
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
                        lg_dv16 = wrapper.forward_last_logits(encs_m["dev"], dv_16_idx, batch_size=256)
                        dv_ev, _ = e26.e25.score_predictions_and_margins_from_logits(
                            lg_dv16, dev_base_16, dev_opp, dev_keep_16, n_entities=16
                        )
                        step_cands.append({
                            "budget_k": int(b_k),
                            "selected_layer_cols": sel_pairs,
                            "step": int(step),
                            "l2_sq": round(float(l2_sq), 6),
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

        best_c = max(step_cands, key=make_dev_key(flip_axes))
        with torch.no_grad():
            for l_o, bw in enumerate(base_down_fp32):
                down_params[l_o].copy_(bw.to(torch.bfloat16))
            for l_o, ct, upd in best_c["_snap_cols"]:
                down_params[l_o][:, ct] = upd
            lg_te_all = wrapper.forward_last_logits(encs_m["test"], batch_size=256)
            te_ev, _ = e26.e25.score_predictions_and_margins_from_logits(
                lg_te_all[te_16_idx], test_base_16, test_opp, tkeep_16, n_entities=16
            )
            alias_prop = None
            if score_alias_a2:
                a2_preds = lg_te_all[te_a2_idx].argmax(dim=-1)
                a2_old_ids = te_gold_all[te_a2_idx]
                fl_hits, fl_old_kept, pr_kept = [], [], []
                for r_i in range(7):
                    sl_r = slice(12 * r_i, 12 * (r_i + 1))
                    if r_i in flip_axes:
                        fl_hits.append(float((a2_preds[sl_r] == test_opp[sl_r]).float().mean().item()))
                        fl_old_kept.append(float((a2_preds[sl_r] == a2_old_ids[sl_r]).float().mean().item()))
                    else:
                        pr_kept.append(float((a2_preds[sl_r] == a2_old_ids[sl_r]).float().mean().item()))
                alias_prop = {
                    "alias_A2_edited3_flip_acc": round(float(np.mean(fl_hits)), 5),
                    "alias_A2_edited3_old_retained_acc": round(float(np.mean(fl_old_kept)), 5),
                    "alias_A2_preserved4_acc": round(float(np.mean(pr_kept)), 5),
                }
            for l_o, bw in enumerate(base_down_fp32):
                down_params[l_o].copy_(bw.to(torch.bfloat16))

        d_ok = e26.e25.passed_edit_axes(best_c["dev"], flip_axes)
        t_ok = e26.e25.passed_edit_axes(te_ev, flip_axes)
        g_accs = e26.e25.group_acc_for_axes(te_ev, flip_axes)
        out_row = {
            "budget_k": int(best_c["budget_k"]),
            "selected_layer_cols": best_c["selected_layer_cols"],
            "step": int(best_c["step"]),
            "l2_sq": float(best_c["l2_sq"]),
            "dev_pass": bool(valid_main and d_ok),
            "success": bool(valid_main and t_ok),
            "test_retention": round(float(e26.e25.retained_frac(te_ev)), 5),
            "test_worst_field_acc": round(float(min(g_accs)), 5),
            "test_mean_edited3_acc": round(float(sum(te_ev["opposite"][j] / 12.0 for j in flip_axes) / 3.0), 5),
        }
        if alias_prop is not None:
            out_row["alias_propagation"] = alias_prop
        return out_row

    interventions_by_k: dict[str, Any] = {}
    for b_k in (1, 2):
        modes_k: dict[str, Any] = {}
        for src_name, ord_map in all_sources.items():
            modes_k[src_name] = {
                kind: run_column_transfer_edit(ord_map[kind][:b_k], kind, score_alias_a2=(src_name == "own"))
                for kind in ("P", "Q")
            }
        # 4 random draws matched to the active-layer multiset of `own` per mask
        rnd_draws = []
        for draw_i in range(4):
            rng_r = np.random.default_rng(910000 + seed * 100 + b_k * 10 + draw_i)
            dr_row: dict[str, Any] = {"draw_idx": draw_i}
            for kind in ("P", "Q"):
                own_layers = [int(fi) // n_per_layer for fi in own_orders[kind][:b_k]]
                l_cnts: dict[int, int] = {}
                for lo_i in own_layers:
                    l_cnts[lo_i] = l_cnts.get(lo_i, 0) + 1
                rnd_cols: list[int] = []
                for lo_i, cnt in sorted(l_cnts.items()):
                    picked = rng_r.choice(n_per_layer, size=cnt, replace=False)
                    rnd_cols.extend(int(lo_i * n_per_layer + int(c)) for c in sorted(picked.tolist()))
                dr_row[kind] = run_column_transfer_edit(rnd_cols, kind, score_alias_a2=False)
            rnd_draws.append(dr_row)
        modes_k["random_layer_matched_draws"] = rnd_draws
        interventions_by_k[f"K_{b_k}"] = modes_k

    return {
        "experiment": "e34",
        "model_key": wrapper.model_key,
        "provenance": wrapper.provenance,
        "orbit_uid": rec_tbl["orbit_uid"],
        "orbit_sha256": rec_tbl["orbit_sha256"],
        "donor_orbit_sha256": rec_tbl["donor_orbit_sha256"],
        "seed": seed,
        "structure": structure,
        "name_quadruplet": quad,
        "bpe_token_ids": bpe_audit,
        "table_main_sha256": rec_tbl["table_main_sha256"],
        "table_donor_sha256": rec_tbl["table_donor_sha256"],
        "protocol_lock_sha256": lock_sha,
        "code_sha256": code_sha,
        "base": {
            "valid": valid_main,
            "main_world": {
                "train_tail_loss": round(loss_m, 6),
                "dev_A1_acc": round(dv_a1_acc, 5),
                "dev_A2_acc": round(dv_a2_acc, 5),
                "dev_neighbors_acc": round(dv_nb_acc, 5),
                "test_A1_acc": round(te_a1_acc, 5),
                "test_A2_acc": round(te_a2_acc, 5),
                "test_neighbors_acc": round(te_nb_acc, 5),
            },
            "donor_worlds": donor_base_stats,
        },
        "column_set_overlap": overlap_by_k,
        "interventions_by_budget": interventions_by_k,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("qwen3_4b", "llama31_8b"), required=True)
    ap.add_argument("--phase", choices=("dev", "main"), required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    lock_sha = e26.verify_protocol_lock(HERE)
    code_sha = e26.sha256_file(Path(__file__))
    e26.configure_determinism(strict=True)
    e26.verify_exclusive_gpus()
    device = torch.device("cuda:0")
    args.out.mkdir(parents=True, exist_ok=True)

    tables_all = json.loads((HERE / "tables_p26.json").read_text(encoding="utf-8"))
    recs = tables_all["e34_dev"] if args.phase == "dev" else tables_all["e34_main"]

    wrapper = e26.UnifiedCausalLMWrapper(args.model, device)
    stock_top = {
        name: param.detach().cpu().clone()
        for name, param in wrapper.lm.named_parameters()
        if any(f".{l}." in name for l in wrapper.active_layers)
    }
    real_enc = wrapper.encode_and_cache([p for p, _ in e26.REAL_FACTS])
    real_ids = e26.encode_word_ids(wrapper.tok, [w for _, w in e26.REAL_FACTS], device)

    if args.phase == "dev" and args.shard == 0:
        aa_path = args.out / f"e34_{args.model}_aa.json"
        if not aa_path.exists():
            h1 = e26.canonical_hash(evaluate_e34_orbit(wrapper, stock_top, real_enc, real_ids, recs[0], code_sha, lock_sha))
            h2 = e26.canonical_hash(evaluate_e34_orbit(wrapper, stock_top, real_enc, real_ids, recs[0], code_sha, lock_sha))
            assert h1 == h2, f"E34 A/A mismatch on {args.model}: {h1} != {h2}"
            e26.save_json(aa_path, {
                "passed": True,
                "model": args.model,
                "hashes": [h1, h2],
                "provenance": wrapper.provenance,
                "protocol_lock_sha256": lock_sha,
                "code_sha256": code_sha,
            })
            e26.report_metric(**{f"e34_{args.model}_aa_passed": 1})
            print(f"[E34 A/A PASSED] {args.model} {h1[:16]}", flush=True)

    for rec_tbl in recs[args.shard :: args.num_shards]:
        seed = int(rec_tbl["seed"])
        dst = args.out / f"e34_{args.model}_{args.phase}_{seed}.json"
        if dst.exists():
            continue
        t0 = time.monotonic()
        out_rec = evaluate_e34_orbit(wrapper, stock_top, real_enc, real_ids, rec_tbl, code_sha, lock_sha)
        dt = round(time.monotonic() - t0, 2)
        out_rec["seconds"] = dt
        e26.save_json(dst, out_rec)

        k1 = out_rec["interventions_by_budget"]["K_1"]
        p_own = 0.5 * (int(k1["own"]["P"]["success"]) + int(k1["own"]["Q"]["success"]))
        p_sn = 0.5 * (int(k1["same_name_diff_bio"]["P"]["success"]) + int(k1["same_name_diff_bio"]["Q"]["success"]))
        p_ft = 0.5 * (int(k1["same_final_subword_diff_bio"]["P"]["success"]) + int(k1["same_final_subword_diff_bio"]["Q"]["success"]))
        p_al = 0.5 * (int(k1["cotrained_alias_same_bio"]["P"]["success"]) + int(k1["cotrained_alias_same_bio"]["Q"]["success"]))
        p_dj = 0.5 * (int(k1["disjoint_name_diff_bio"]["P"]["success"]) + int(k1["disjoint_name_diff_bio"]["Q"]["success"]))
        e26.report_metric(seed=seed, k1_own=p_own, k1_same_name=p_sn, k1_same_lasttok=p_ft, k1_alias=p_al, k1_disj=p_dj, seconds=dt)
        print(
            f"[E34 {args.model} {args.phase}] {rec_tbl['orbit_uid']} A1={rec_tbl['name_quadruplet']['A_1']} "
            f"K1_pass(own={p_own:.2f}, same_name={p_sn:.2f}, lasttok={p_ft:.2f}, alias={p_al:.2f}, disj={p_dj:.2f}) ({dt}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
