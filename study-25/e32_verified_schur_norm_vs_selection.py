"""E32 (Series P25): Pre-Verified Schur Complement Norm-vs.-Selection Test With Actual rho_A = 0.25,
3-Restart Monotonic Nested-Subspace Carryover Solver, and Head-to-Head Simple Baselines.

Fixes both diagnostic findings from Audit 07ec75f on E28-A:
  1. Asserts exact empirical flip-relative block correlations (`actual_rho_A == 0.25`, `actual_rho_B in {0.00, 0.25}`,
     `off_block == 0.000000`) on EVERY `L` and `X` table BEFORE initializing or training `SubwordResNet28`
     (`40` strictly non-isomorphic Schur orbits = `80` models, `0` overlap with P24's `40` rho_A=0.00 control orbits).
  2. Replaces single-start independent per-budget optimization with a 3-restart warm-started solver with explicit
     nested-subspace carryover across `BUDGETS_E32 = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64)`, guaranteeing monotone
     non-increasing `dev`-feasible squared norms (`0` non-monotone `dev` norm violations by construction).
"""
from __future__ import annotations

import argparse
import hashlib
import json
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
BUDGETS_E32 = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64)
SNAP_STEPS_E32 = (20, 40, 64, 96, 128)
N_RESTARTS_E32 = 3


class SubwordResNet28(nn.Module):
    """Controlled 2-layer contextual residual MLP with token embeddings (no self-attention)."""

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

    def forward_with_ent0(self, x_seq: torch.Tensor, ent0_override: torch.Tensor | None = None, return_h1: bool = False):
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
        lg = self.head(h2)
        if return_h1:
            return lg, h1
        return lg


def solve_two_sided_qp_exact(gram: np.ndarray, target_idx: tuple[int, ...], eps_pres: float = 0.0, ridge: float = 1e-6) -> float:
    h = np.asarray(gram, dtype=np.float64)
    n = h.shape[0]
    mean_d = max(float(np.mean(np.diag(h))), 1e-12)
    h_reg = h + (ridge * mean_d) * np.eye(n, dtype=np.float64)
    if eps_pres <= 1e-12:
        t_list = list(target_idx)
        p_list = [i for i in range(n) if i not in set(target_idx)]
        if not p_list:
            return e25.solve_box_slack_qp_exact(h_reg, target_idx, tau_preserved=0.0, ridge=0.0)
        h_tt = h_reg[np.ix_(t_list, t_list)]
        h_tp = h_reg[np.ix_(t_list, p_list)]
        h_pp = h_reg[np.ix_(p_list, p_list)]
        h_schur = h_tt - h_tp @ np.linalg.solve(h_pp, h_tp.T)
        return e25.solve_box_slack_qp_exact(h_schur, tuple(range(len(t_list))), tau_preserved=0.0, ridge=1e-7)
    return e25.solve_box_slack_qp_exact(h_reg, target_idx, tau_preserved=eps_pres, ridge=0.0)


def run_nested_carryover_multirestart_editor(
    batched_shifts_fn,
    base_vec: torch.Tensor,
    orders_by_mask: dict[str, np.ndarray],
    mask_map: dict[str, tuple[int, ...]],
    two_sided: bool,
    tau_val: float,
    valid: bool,
    seed_base: int,
) -> dict[str, Any]:
    """3-restart warm-started optimization with explicit nested-subspace carryover across BUDGETS_E32."""
    dev = base_vec.device
    d_dim = int(base_vec.shape[0])
    n_attr = 7
    mask_names = list(mask_map.keys())
    eps_twosided = 0.025
    tr_buf = 0.008 if two_sided else -0.025

    prev_best_dev_cand: dict[str, tuple[tuple[int, float, int, int], torch.Tensor, int, int, float, bool]] = {}
    chosen_by_mask_k: dict[str, list[tuple[torch.Tensor, int, int, float, bool, bool]]] = {mn: [] for mn in mask_names}

    def grade_dev_vec(rd: np.ndarray, ts: set[int]) -> tuple[bool, float]:
        min_t = min(float(rd[j]) for j in ts)
        p_vals = [float(rd[j]) for j in range(n_attr) if j not in ts]
        if two_sided:
            mx = max(abs(x) for x in p_vals) if p_vals else 0.0
            ok = (min_t >= 1.0 - 1e-6) and (mx <= eps_twosided + 1e-6)
            viol = max(0.0, 1.0 - min_t) + max(0.0, mx - eps_twosided)
        else:
            mx = max(p_vals) if p_vals else 0.0
            ok = (min_t >= 1.0 - 1e-6) and (mx <= float(tau_val) + 1e-6)
            viol = max(0.0, 1.0 - min_t) + max(0.0, mx - float(tau_val))
        return ok, viol

    for bk in BUDGETS_E32:
        # Batch `(mask_names x N_RESTARTS_E32)` = 6 trajectories simultaneously at budget `bk`
        jobs_meta = []
        sups_list = []
        trows_list = []
        init_vecs = []
        for m_idx, mn in enumerate(mask_names):
            t_idx = mask_map[mn]
            sv = np.zeros(d_dim, dtype=np.float32)
            sv[orders_by_mask[mn][:bk]] = 1.0
            tm = [1.0 if j in t_idx else 0.0 for j in range(n_attr)]
            for r_i in range(N_RESTARTS_E32):
                jobs_meta.append((mn, r_i))
                sups_list.append(sv)
                trows_list.append(tm)
                if r_i == 0 and mn in prev_best_dev_cand and prev_best_dev_cand[mn][5]:
                    init_vecs.append(prev_best_dev_cand[mn][1].detach().clone())
                elif r_i <= 1:
                    init_vecs.append(base_vec.detach().clone())
                else:
                    g_cpu = torch.Generator(device="cpu").manual_seed(seed_base + bk * 100 + m_idx * 10 + r_i)
                    noise = torch.randn(d_dim, generator=g_cpu, dtype=base_vec.dtype).to(dev) * 0.04
                    init_vecs.append(base_vec.detach().clone() + noise * torch.from_numpy(sv).to(dev))

        sup_t = torch.from_numpy(np.stack(sups_list, axis=0)).to(dev)
        targ_t = torch.tensor(trows_list, dtype=torch.float32, device=dev)
        pres_t = 1.0 - targ_t
        z_vecs = torch.stack(init_vecs, dim=0).detach().clone().requires_grad_(True)
        e_opt = torch.optim.Adam([z_vecs], lr=0.048)

        # Initialize best candidate at budget `bk` with explicit carryover from `< bk`!
        best_for_mask: dict[str, tuple[tuple[int, float, int, int], torch.Tensor, int, int, float, bool, bool]] = {}
        for mn in mask_names:
            if mn in prev_best_dev_cand:
                sk_p, vec_p, orig_k, st_p, nsq_p, ok_p = prev_best_dev_cand[mn]
                best_for_mask[mn] = (sk_p, vec_p.clone(), orig_k, st_p, nsq_p, ok_p, True)

        for step in range(1, max(SNAP_STEPS_E32) + 1):
            e_opt.zero_grad(set_to_none=True)
            d_tr = batched_shifts_fn(z_vecs, "train")
            if two_sided:
                pres_pen = (F.relu(d_tr.abs() - tr_buf) * pres_t).pow(2).sum(dim=1)
            else:
                pres_pen = (F.relu(d_tr - (float(tau_val) + tr_buf)) * pres_t).pow(2).sum(dim=1)
            l2_w = 2e-3 if step <= 40 else (8e-3 if step <= 96 else 2.0e-2)
            loss = (
                (F.relu(1.05 - d_tr) * targ_t).pow(2).sum(dim=1)
                + 3.0 * pres_pen
                + l2_w * (z_vecs - base_vec.unsqueeze(0)).pow(2).sum(dim=1)
            ).sum()
            loss.backward()
            with torch.no_grad():
                z_vecs.grad.mul_(sup_t)
            e_opt.step()
            with torch.no_grad():
                z_vecs.copy_(base_vec.unsqueeze(0) + (z_vecs - base_vec.unsqueeze(0)) * sup_t)

            if step in SNAP_STEPS_E32:
                with torch.no_grad():
                    d_dv = batched_shifts_fn(z_vecs, "dev").cpu().numpy()
                    nsq = (z_vecs - base_vec.unsqueeze(0)).pow(2).sum(dim=1).cpu().numpy()
                    vc = z_vecs.detach().clone()
                    for ic, (mn, _ri) in enumerate(jobs_meta):
                        ok_d, viol = grade_dev_vec(d_dv[ic], set(mask_map[mn]))
                        sk = (1, -float(nsq[ic]), -int(bk), -int(step)) if ok_d else (0, -float(viol), -float(nsq[ic]), -int(step))
                        if mn not in best_for_mask or sk > best_for_mask[mn][0]:
                            best_for_mask[mn] = (sk, vc[ic].clone(), int(bk), int(step), float(nsq[ic]), bool(ok_d), False)

        for mn in mask_names:
            sk_b, vec_b, orig_k, st_b, nsq_b, ok_b, carried = best_for_mask[mn]
            prev_best_dev_cand[mn] = (sk_b, vec_b.clone(), orig_k, st_b, nsq_b, ok_b)
            chosen_by_mask_k[mn].append((vec_b.clone(), orig_k, st_b, nsq_b, ok_b, carried))

    # Assert 0 non-monotonic dev-feasible norm violations across nested budgets!
    for mn in mask_names:
        prev_dev_l2 = None
        for _vec, _ok_k, _st, nsq_b, ok_b, _car in chosen_by_mask_k[mn]:
            if ok_b:
                if prev_dev_l2 is not None:
                    assert nsq_b <= prev_dev_l2 + 1e-9, f"Non-monotone dev norm on {mn}: {nsq_b} > {prev_dev_l2}"
                prev_dev_l2 = nsq_b

    # Open `test` ONCE for the dev-selected candidate at each (mask, budget_k)
    flat_vecs = []
    flat_meta = []
    for mn in mask_names:
        for i_k, bk in enumerate(BUDGETS_E32):
            vec_b, orig_k, st_b, nsq_b, ok_b, carried = chosen_by_mask_k[mn][i_k]
            flat_vecs.append(vec_b)
            flat_meta.append((mn, bk, orig_k, st_b, nsq_b, ok_b, carried))

    with torch.no_grad():
        d_te = batched_shifts_fn(torch.stack(flat_vecs, dim=0), "test").cpu().numpy()

    ed_rows: dict[str, list[dict[str, Any]]] = {mn: [] for mn in mask_names}
    for ic, (mn, bk, orig_k, st_b, nsq_b, ok_d, carried) in enumerate(flat_meta):
        ts = set(mask_map[mn])
        rt = d_te[ic]
        min_t = min(float(rt[j]) for j in ts)
        p_vals = [float(rt[j]) for j in range(n_attr) if j not in ts]
        max_p = max(p_vals) if p_vals else 0.0
        min_p = min(p_vals) if p_vals else 0.0
        max_abs_p = max(abs(x) for x in p_vals) if p_vals else 0.0
        if two_sided:
            ok_t = bool(valid and (min_t >= 1.0 - 1e-6) and (max_abs_p <= eps_twosided + 1e-6))
        else:
            ok_t = bool(valid and (min_t >= 1.0 - 1e-6) and (max_p <= float(tau_val) + 1e-6))
        ed_rows[mn].append({
            "budget_k": int(bk),
            "origin_budget_k": int(orig_k),
            "carried_over": bool(carried),
            "step": int(st_b),
            "best_found_l2_sq": round(float(nsq_b), 6),
            "dev_pass": bool(valid and ok_d),
            "test_min_target_shift": round(min_t, 5),
            "test_max_preserved_shift": round(max_p, 5),
            "test_min_preserved_shift": round(min_p, 5),
            "test_max_abs_preserved_shift": round(max_abs_p, 5),
            "success": ok_t,
        })

    n_b = len(BUDGETS_E32)
    ranks, dev_sel, min_pass_l2_sq = {}, {}, {}
    for mn in mask_names:
        ranks[mn] = next((i for i, r in enumerate(ed_rows[mn]) if r["success"]), n_b)
        fi = next((i for i, r in enumerate(ed_rows[mn]) if r["dev_pass"]), None)
        dev_sel[mn] = {
            "dev_found": fi is not None,
            "first_dev_k": ed_rows[mn][fi]["budget_k"] if fi is not None else None,
            "first_dev_test_success": bool(ed_rows[mn][fi]["success"]) if fi is not None else False,
            "k64_carryover_dev_pass": bool(ed_rows[mn][-1]["dev_pass"]),
            "k64_carryover_test_success": bool(ed_rows[mn][-1]["success"]),
            "k64_carryover_best_found_l2_sq": float(ed_rows[mn][-1]["best_found_l2_sq"]),
        }
        p_l2 = [r["best_found_l2_sq"] for r in ed_rows[mn] if r["success"]]
        min_pass_l2_sq[mn] = min(p_l2) if p_l2 else None

    return {
        "edits": ed_rows,
        "ranks": ranks,
        "dev_selected": dev_sel,
        "best_found_test_passing_l2_sq": min_pass_l2_sq,
    }


def eval_e32_schur_pair(rec_tbl: dict[str, Any], dev: torch.device, code_sha: str, lock_sha: str) -> dict[str, Any]:
    seed = int(rec_tbl["seed"])
    rho_b = float(rec_tbl["rho_B"])
    l_np = np.array(rec_tbl["L"], dtype=np.int64)
    x_np = np.array(rec_tbl["X"], dtype=np.int64)
    assert hashlib.sha256(json.dumps(l_np.tolist(), separators=(",", ":")).encode("utf-8")).hexdigest() == rec_tbl["L_sha256"]
    assert hashlib.sha256(json.dumps(x_np.tolist(), separators=(",", ":")).encode("utf-8")).hexdigest() == rec_tbl["X_sha256"]

    # MANDATORY PRE-TRAINING CORRELATION AUDIT (Audit 07ec75f P1): verify actual_rho_A == 0.25 BEFORE training!
    ver_corr = {
        "L": mt25.assert_schur_two_block_correlations(l_np, "L", want_rho_a=0.25, want_rho_b=rho_b),
        "X": mt25.assert_schur_two_block_correlations(x_np, "X", want_rho_a=0.25, want_rho_b=rho_b),
    }

    rng_s = np.random.default_rng(seed + 4800)
    rels = 16 + rng_s.permutation(7)
    grid = np.indices((16, 7, 4, 4)).reshape(4, -1).T
    ent_i, rel_j, c_a, c_b = grid.T
    seq = np.stack([ent_i, rels[rel_j], 24 + c_a, 28 + c_b], axis=1).astype(np.int64)
    fold = (c_a + c_b) % 4
    splits = {
        "train": (seq[fold < 2], ent_i[fold < 2], rel_j[fold < 2]),
        "dev": (seq[fold == 2], ent_i[fold == 2], rel_j[fold == 2]),
        "test": (seq[fold == 3], ent_i[fold == 3], rel_j[fold == 3]),
    }

    models_out = []
    for st, table in (("L", l_np), ("X", x_np)):
        st_off = 0 if st == "L" else 1
        torch.manual_seed(252000 + seed * 10 + st_off)
        model = SubwordResNet28(vocab=32, d_model=64, d_ff=192).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
        tr_rng = np.random.default_rng(352000 + seed * 10 + st_off)
        x_tr = torch.from_numpy(splits["train"][0]).to(dev)
        y_tr = torch.from_numpy(table[splits["train"][1], splits["train"][2]]).long().to(dev)
        for _ in range(32):
            perm = torch.from_numpy(tr_rng.permutation(len(x_tr))).to(dev)
            for b_st in range(0, len(x_tr), 128):
                idx = perm[b_st : b_st + 128]
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(model.forward_with_ent0(x_tr[idx]), y_tr[idx]).backward()
                opt.step()
        model.eval().requires_grad_(False)

        with torch.no_grad():
            tr_n_mask = splits["train"][1] != 0
            x_tr_n = torch.from_numpy(splits["train"][0][tr_n_mask]).to(dev)
            lg_tr_n, h1_tr_n = model.forward_with_ent0(x_tr_n, return_h1=True)
            h1_aug = torch.cat([h1_tr_n.double(), torch.ones((h1_tr_n.shape[0], 1), device=dev, dtype=torch.float64)], dim=1)
            w_lens = torch.linalg.lstsq(h1_aug, lg_tr_n.double()).solution

        base_vec = model.tok.weight[0].detach().clone()
        y_e0 = table[0]
        seqs_0, rels_0, margins_sp, fin_lp_tr, lens_lp_tr = {}, {}, {}, [], []
        for sp in ("train", "dev", "test"):
            xs, es, rs = splits[sp]
            x0 = torch.from_numpy(xs[es == 0]).to(dev)
            r0 = rs[es == 0]
            seqs_0[sp], rels_0[sp] = x0, r0
            with torch.no_grad():
                lg0, h1_0 = model.forward_with_ent0(x0, base_vec, return_h1=True)
                lp0 = torch.log_softmax(lg0.float(), dim=-1)
                h1_0_aug = torch.cat([h1_0.double(), torch.ones((h1_0.shape[0], 1), device=dev, dtype=torch.float64)], dim=1)
                lp_lens0 = torch.log_softmax((h1_0_aug @ w_lens).float(), dim=-1)
                mv = []
                for j in range(7):
                    ob = int(y_e0[j])
                    sub = lg0[r0 == j].float()
                    mv.append(float((sub[:, 1 - ob] - sub[:, ob]).mean().item()))
                    if sp == "train":
                        fin_lp_tr.append(float(lp0[r0 == j, 1 - ob].mean().item()))
                        lens_lp_tr.append(float(lp_lens0[r0 == j, 1 - ob].mean().item()))
                margins_sp[sp] = np.array(mv, dtype=np.float64)

        valid = bool(np.all(margins_sp["dev"] < -0.5) and np.all(margins_sp["test"] < -0.5))

        m0_abs = np.maximum(np.abs(margins_sp["train"]), 1e-4)
        grads = []
        for j in range(7):
            v = base_vec.detach().clone().requires_grad_(True)
            ob = int(y_e0[j])
            sub = model.forward_with_ent0(seqs_0["train"][rels_0["train"] == j], v)
            (((sub[:, 1 - ob] - sub[:, ob]).mean()) / float(m0_abs[j])).backward()
            grads.append(v.grad.detach().double().cpu().numpy())
        j_mat = np.stack(grads, axis=0)
        gram_phys = j_mat @ j_mat.T

        preedit = e25.score_blind_predictors_7x7(
            gram_raw=gram_phys,
            margins_train=margins_sp["train"].tolist(),
            final_flip_logp=fin_lp_tr,
            lens_flip_logp=lens_lp_tr,
            structure=st,
            masks=e25.MASKS_SCHUR,
            known_P_cheaper_in_L=False,
            margins_already_divided_in_gram=True,
            rtol=e25.RTOL_DEFAULT,
        )
        qp_eq_p = solve_two_sided_qp_exact(gram_phys, e25.MASKS_SCHUR["P"], eps_pres=0.0)
        qp_eq_q = solve_two_sided_qp_exact(gram_phys, e25.MASKS_SCHUR["Q"], eps_pres=0.0)
        preedit["per_mask"]["P"]["QP_phys_twosided"] = qp_eq_p
        preedit["per_mask"]["Q"]["QP_phys_twosided"] = qp_eq_q
        qp2_pair = e25.compute_subspace_predictor_pair(qp_eq_p, qp_eq_q, rtol=e25.RTOL_DEFAULT)
        preedit["pair_comparisons"]["QP_phys_twosided"] = qp2_pair
        preedit["pair_signs_P_cheaper"]["QP_phys_twosided"] = int(qp2_pair["sign_P_cheaper"])
        preedit["pair_rel_diffs_P_cheaper"]["QP_phys_twosided"] = float(qp2_pair["rel_diff_P_cheaper"])

        old_t = torch.tensor([int(y_e0[j]) for j in range(7)], dtype=torch.long, device=dev)
        opp_t = 1 - old_t
        rel_t = {sp: torch.from_numpy(rels_0[sp]).long().to(dev) for sp in ("train", "dev", "test")}
        m0_t = {sp: torch.from_numpy(margins_sp[sp]).float().to(dev) for sp in ("train", "dev", "test")}
        m0_abs_t = {sp: torch.clamp(m0_t[sp].abs(), min=1e-4) for sp in ("train", "dev", "test")}

        def batched_shifts(cvecs: torch.Tensor, sp: str) -> torch.Tensor:
            x_sp, r_sp = seqs_0[sp], rel_t[sp]
            lg = model.forward_with_ent0(x_sp.unsqueeze(0).expand(cvecs.shape[0], -1, -1), ent0_override=cvecs).float()
            cols = []
            for j in range(7):
                sub = lg[:, r_sp == j, :]
                mj = (sub[:, :, opp_t[j]] - sub[:, :, old_t[j]]).mean(dim=1)
                cols.append((mj - m0_t[sp][j]) / m0_abs_t[sp][j])
            return torch.stack(cols, dim=1)

        orders_sum, orders_con = {}, {}
        sub8_qp = {}
        for m_name, t_idx in e25.MASKS_SCHUR.items():
            p_idx = [j for j in range(7) if j not in t_idx]
            g_sum = j_mat[list(t_idx)].sum(axis=0)
            g_pres_rms = np.sqrt(np.mean(j_mat[p_idx] ** 2, axis=0) + 1e-4 * float(np.mean(j_mat ** 2)))
            orders_sum[m_name] = np.argsort(-np.abs(g_sum), kind="stable")
            orders_con[m_name] = np.argsort(-(np.abs(g_sum) / g_pres_rms), kind="stable")
            j_sub8 = j_mat[:, orders_sum[m_name][:8]]
            sub8_qp[m_name] = e25.solve_box_slack_qp_exact(j_sub8 @ j_sub8.T, t_idx, tau_preserved=0.0, ridge=1e-3)

        sub8_pair = e25.compute_subspace_predictor_pair(sub8_qp["P"], sub8_qp["Q"], rtol=e25.RTOL_DEFAULT)
        preedit["pair_comparisons"]["QP_phys_subspace_K8"] = sub8_pair
        preedit["pair_signs_P_cheaper"]["QP_phys_subspace_K8"] = int(sub8_pair["sign_P_cheaper"])

        sb = 600000 + seed * 10 + st_off
        ed_sum_onesided = run_nested_carryover_multirestart_editor(batched_shifts, base_vec, orders_sum, e25.MASKS_SCHUR, False, 0.0, valid, sb + 1000)
        ed_sum_twosided = run_nested_carryover_multirestart_editor(batched_shifts, base_vec, orders_sum, e25.MASKS_SCHUR, True, 0.0, valid, sb + 2000)
        ed_con_onesided = run_nested_carryover_multirestart_editor(batched_shifts, base_vec, orders_con, e25.MASKS_SCHUR, False, 0.0, valid, sb + 3000)

        full_onesided = {mn: ed_sum_onesided["edits"][mn][-1] for mn in ("P", "Q")}
        full_twosided = {mn: ed_sum_twosided["edits"][mn][-1] for mn in ("P", "Q")}

        models_out.append({
            "seed": seed,
            "structure": st,
            "orbit_uid": rec_tbl["orbit_uid"],
            "verified_actual_rho_A": float(ver_corr[st]["actual_rho_A_mean"]),
            "verified_actual_rho_B": float(ver_corr[st]["actual_rho_B_mean"]),
            "verified_max_abs_off_block": float(ver_corr[st]["actual_max_abs_off_block"]),
            "base": {"valid": valid},
            "preedit": preedit,
            "editors": {
                "sumgrad_onesided_tau0": ed_sum_onesided,
                "sumgrad_twosided_eps0025": ed_sum_twosided,
                "contrast_onesided_tau0": ed_con_onesided,
                "full_space_K64_carryover_onesided": full_onesided,
                "full_space_K64_carryover_twosided": full_twosided,
            },
        })

    return {
        "experiment": "e32",
        "orbit_uid": rec_tbl["orbit_uid"],
        "orbit_sha256": rec_tbl["orbit_sha256"],
        "seed": seed,
        "tag": rec_tbl["tag"],
        "rho_A_actual": 0.25,
        "rho_crit": 0.15625,
        "rho_B": rho_b,
        "verified_correlations": ver_corr,
        "L_sha256": rec_tbl["L_sha256"],
        "X_sha256": rec_tbl["X_sha256"],
        "protocol_lock_sha256": lock_sha,
        "code_sha256": code_sha,
        "models": models_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("dev", "main"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    lock_sha = e25.verify_protocol_lock(HERE)
    code_sha = e25.sha256_file(Path(__file__))
    e25.configure_determinism(strict=True)
    e25.verify_exclusive_gpus()
    dev = torch.device("cuda:0")
    args.out.mkdir(parents=True, exist_ok=True)

    tbl_bundle = json.loads((HERE / "tables_p25.json").read_text(encoding="utf-8"))
    schur_records = tbl_bundle["e32_dev"] if args.phase == "dev" else tbl_bundle["e32_main"]

    if args.phase == "dev":
        aa_path = args.out / "e32_aa.json"
        if not aa_path.exists():
            h1 = e25.canonical_hash(eval_e32_schur_pair(schur_records[0], dev, code_sha, lock_sha))
            h2 = e25.canonical_hash(eval_e32_schur_pair(schur_records[0], dev, code_sha, lock_sha))
            assert h1 == h2, f"E32 A/A mismatch: {h1} != {h2}"
            e25.save_json(aa_path, {"passed": True, "hashes": [h1, h2], "protocol_lock_sha256": lock_sha, "code_sha256": code_sha})
            e25.report_metric(e32_aa_passed=1)
            print(f"[E32 A/A PASSED] {h1[:16]}", flush=True)

    for rec_t in schur_records:
        sd = int(rec_t["seed"])
        dst = args.out / f"e32_{args.phase}_{sd}.json"
        if dst.exists():
            continue
        t0 = time.monotonic()
        res = eval_e32_schur_pair(rec_t, dev, code_sha, lock_sha)
        dt = round(time.monotonic() - t0, 2)
        res["seconds"] = dt
        e25.save_json(dst, res)
        ml, mx = res["models"]
        # Positive `inc_pref` => incomplete 3-of-4 block has smaller best-found two-sided feasible norm than complete 3-of-3!
        def pref_inc(m_obj: dict[str, Any]) -> float:
            f2 = m_obj["editors"]["full_space_K64_carryover_twosided"]
            inc_k, cmp_k = ("P", "Q") if m_obj["structure"] == "L" else ("Q", "P")
            oi, oc = bool(f2[inc_k]["success"]), bool(f2[cmp_k]["success"])
            if oi and oc:
                return float(e25.relative_cost_sign(f2[inc_k]["best_found_l2_sq"], f2[cmp_k]["best_found_l2_sq"]))
            if oi != oc:
                return 1.0 if oi else -1.0
            return 0.0
        orb_pref = 0.5 * (pref_inc(ml) + pref_inc(mx))
        e25.report_metric(seed=sd, rho_A=0.25, rho_B=res["rho_B"], twosided_inc_pref=orb_pref, seconds=dt)
        print(f"[E32 {args.phase}] {res['orbit_uid']} rho_A=0.25 rho_B={res['rho_B']:.2f} twosided_inc_pref={orb_pref:+.2f} ({dt}s)", flush=True)


if __name__ == "__main__":
    main()
