"""E28 (Series P24): Mechanistic Norm-vs.-Coordinate-Selection Dissociation, Two-Sided Zero-Drift Schur,
and Generalized Partial-vs.-Whole Threshold Curve m in {1, 2, 3} of q = 4.

Part E28-A (40 strictly non-isomorphic Schur orbits = 80 SubwordResNet28 checkpoints):
  - Fixes `soker_intrinsic` to use genuine intermediate hidden-layer `h1` least-squares logit-lens log-probs
    distinct from final `h2 -> head` log-probs.
  - Exports exact 7x64 parameter Jacobian J on entity-0 embedding coordinates and compares FOUR editors on identical weights:
      1. `full_min_norm` (K=64 unconstrained-coordinate penalty-ramp minimum-L2 solver) under BOTH
         one-sided preserved shift (<= 0.00) and two-sided zero-drift (|shift| <= 0.025),
      2. `sumgrad_topk` (K in {1,2,4,8,12,16,24,32,48,64}) under BOTH one-sided (<= 0.00) and two-sided (|shift| <= 0.025),
      3. `contrast_topk` (K in {1..64}, penalizing preserved-attribute column norm during coordinate selection), and
      4. `common_random_mask` (8 shared random K=24 masks per model, evaluating P and Q on the EXACT SAME subspace S
         and testing subspace-restricted `QP_phys(J_{:, S})` vs `R_contrast(J_{:, S})`).

Part E28-B (Generalized Partial-vs.-Whole Slack Threshold Curve m in {1, 2, 3} vs q = 4):
  - Tests `C_tau(4) < C_tau(m) <=> rho > (1 + tau) / (m + 1 - (m - 1)*tau)`:
      * tau = 0.00 => rho*(1,0)=0.500, rho*(2,0)=0.3333, rho*(3,0)=0.250
      * tau = 0.25 => rho*(1,0.25)=0.625, rho*(2,0.25)=0.4545, rho*(3,0.25)=0.3571
    first on exact controlled equicorrelated tangent systems and second across 140 trained 2-block residual MLPs
    (20 seeds x 7 coupling tiers m_swap in {0, 1, 2, 3, 4, 6, 8}) on exact QP cost, full-space minimum-L2 norm, and K-rank.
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

import engine24 as e24

HERE = Path(__file__).resolve().parent
BUDGETS_E28 = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64)
SNAP_STEPS_E28 = (20, 40, 64, 96, 128)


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
    """When eps_pres == 0, exact equality (J delta)_{not T} = 0 and inequality (J delta)_T >= 1 reduces to Schur complement QP!"""
    h = np.asarray(gram, dtype=np.float64)
    n = h.shape[0]
    mean_d = max(float(np.mean(np.diag(h))), 1e-12)
    h_reg = h + (ridge * mean_d) * np.eye(n, dtype=np.float64)
    if eps_pres <= 1e-12:
        t_list = list(target_idx)
        p_list = [i for i in range(n) if i not in set(target_idx)]
        if not p_list:
            return e24.solve_box_slack_qp_exact(h_reg, target_idx, tau_preserved=0.0, ridge=0.0)
        h_tt = h_reg[np.ix_(t_list, t_list)]
        h_tp = h_reg[np.ix_(t_list, p_list)]
        h_pp = h_reg[np.ix_(p_list, p_list)]
        h_schur = h_tt - h_tp @ np.linalg.solve(h_pp, h_tp.T)
        # On Schur complement, all entries in t_list are targets with rhs >= 1
        return e24.solve_box_slack_qp_exact(h_schur, tuple(range(len(t_list))), tau_preserved=0.0, ridge=1e-7)
    return e24.solve_box_slack_qp_exact(h_reg, target_idx, tau_preserved=eps_pres, ridge=0.0)


def run_batched_masked_editor(
    batched_shifts_fn,
    base_vec: torch.Tensor,
    jobs: list[tuple[str, int]],
    sups: list[np.ndarray],
    t_rows: list[list[float]],
    mask_map: dict[str, tuple[int, ...]],
    two_sided: bool,
    tau_val: float,
    valid: bool,
) -> dict[str, Any]:
    dev = base_vec.device
    n_attr = len(t_rows[0])
    c_tot = len(jobs)
    sup_t = torch.from_numpy(np.stack(sups, axis=0)).to(dev)
    targ_t = torch.tensor(t_rows, dtype=torch.float32, device=dev)
    pres_t = 1.0 - targ_t
    z_vecs = base_vec.unsqueeze(0).repeat(c_tot, 1).detach().clone().requires_grad_(True)
    e_opt = torch.optim.Adam([z_vecs], lr=0.048)
    best_snaps = [None] * c_tot

    eps_twosided = 0.025  # strict two-sided |shift| <= 0.025 normalized margin units
    tr_buf = 0.008 if two_sided else -0.025

    for step in range(1, max(SNAP_STEPS_E28) + 1):
        e_opt.zero_grad(set_to_none=True)
        d_tr = batched_shifts_fn(z_vecs, "train")
        if two_sided:
            pres_pen = (F.relu(d_tr.abs() - tr_buf) * pres_t).pow(2).sum(dim=1)
        else:
            pres_pen = (F.relu(d_tr - (float(tau_val) + tr_buf)) * pres_t).pow(2).sum(dim=1)
        # Progressive L2 shrinkage once constraints are satisfied so minimum-L2 norm is well-estimated!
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

        if step in SNAP_STEPS_E28:
            with torch.no_grad():
                d_dv = batched_shifts_fn(z_vecs, "dev").cpu().numpy()
                nsq = (z_vecs - base_vec.unsqueeze(0)).pow(2).sum(dim=1).cpu().numpy()
                vc = z_vecs.detach().clone()
                for ic, (mn, _bk) in enumerate(jobs):
                    ts = set(mask_map[mn])
                    rd = d_dv[ic]
                    min_t = min(float(rd[j]) for j in ts)
                    p_vals = [float(rd[j]) for j in range(n_attr) if j not in ts]
                    max_p = max(p_vals) if p_vals else 0.0
                    max_abs_p = max(abs(x) for x in p_vals) if p_vals else 0.0
                    if two_sided:
                        ok_d = (min_t >= 1.0 - 1e-6) and (max_abs_p <= eps_twosided + 1e-6)
                        viol = max(0.0, 1.0 - min_t) + max(0.0, max_abs_p - eps_twosided)
                    else:
                        ok_d = (min_t >= 1.0 - 1e-6) and (max_p <= float(tau_val) + 1e-6)
                        viol = max(0.0, 1.0 - min_t) + max(0.0, max_p - float(tau_val))
                    sk = (1, -float(nsq[ic]), -step) if ok_d else (0, -viol, -float(nsq[ic]), -step)
                    if best_snaps[ic] is None or sk > best_snaps[ic][0]:
                        best_snaps[ic] = (sk, vc[ic].clone(), step, float(nsq[ic]), bool(ok_d))

    with torch.no_grad():
        ch_vecs = torch.stack([b[1] for b in best_snaps], dim=0)
        d_te = batched_shifts_fn(ch_vecs, "test").cpu().numpy()

    ed_rows: dict[str, list[dict[str, Any]]] = {mn: [] for mn in mask_map}
    for ic, (mn, bk) in enumerate(jobs):
        _, _, step, nsq, ok_d = best_snaps[ic]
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
            "step": int(step),
            "l2_sq": round(float(nsq), 6),
            "dev_pass": bool(valid and ok_d),
            "test_min_target_shift": round(min_t, 5),
            "test_max_preserved_shift": round(max_p, 5),
            "test_min_preserved_shift": round(min_p, 5),
            "test_max_abs_preserved_shift": round(max_abs_p, 5),
            "success": ok_t,
        })

    n_b = len(ed_rows[next(iter(mask_map))])
    ranks = {}
    dev_sel = {}
    min_pass_l2_sq = {}
    nonmonotone = {}
    for mn in mask_map:
        ranks[mn] = next((i for i, r in enumerate(ed_rows[mn]) if r["success"]), n_b)
        fi = next((i for i, r in enumerate(ed_rows[mn]) if r["dev_pass"]), None)
        dev_sel[mn] = {
            "dev_found": fi is not None,
            "selected_k": ed_rows[mn][fi]["budget_k"] if fi is not None else None,
            "test_success": bool(ed_rows[mn][fi]["success"]) if fi is not None else False,
        }
        p_l2 = [r["l2_sq"] for r in ed_rows[mn] if r["success"]]
        min_pass_l2_sq[mn] = min(p_l2) if p_l2 else None
        seen_p, nm = False, False
        for r in ed_rows[mn]:
            if r["success"]:
                seen_p = True
            elif seen_p:
                nm = True
        nonmonotone[mn] = nm

    return {
        "edits": ed_rows,
        "ranks": ranks,
        "dev_selected": dev_sel,
        "min_pass_l2_sq": min_pass_l2_sq,
        "nonmonotone": nonmonotone,
    }


def eval_e28a_schur_pair(rec_tbl: dict[str, Any], dev: torch.device, code_sha: str, lock_sha: str) -> dict[str, Any]:
    seed = int(rec_tbl["seed"])
    rho_b = float(rec_tbl["rho_B"])
    l_np = np.array(rec_tbl["L"], dtype=np.int64)
    x_np = np.array(rec_tbl["X"], dtype=np.int64)
    assert hashlib.sha256(json.dumps(l_np.tolist(), separators=(",", ":")).encode("utf-8")).hexdigest() == rec_tbl["L_sha256"]
    assert hashlib.sha256(json.dumps(x_np.tolist(), separators=(",", ":")).encode("utf-8")).hexdigest() == rec_tbl["X_sha256"]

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
        torch.manual_seed(248000 + seed * 10 + st_off)
        model = SubwordResNet28(vocab=32, d_model=64, d_ff=192).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
        tr_rng = np.random.default_rng(348000 + seed * 10 + st_off)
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

        # Fit frozen linear logit-lens probe on intermediate layer h1 over neighbor training rows (ent != 0)
        with torch.no_grad():
            tr_n_mask = splits["train"][1] != 0
            x_tr_n = torch.from_numpy(splits["train"][0][tr_n_mask]).to(dev)
            lg_tr_n, h1_tr_n = model.forward_with_ent0(x_tr_n, return_h1=True)
            # Least-squares linear readout from [h1, 1] -> model logits (genuine intermediate-layer logit lens!)
            h1_aug = torch.cat([h1_tr_n.double(), torch.ones((h1_tr_n.shape[0], 1), device=dev, dtype=torch.float64)], dim=1)
            w_lens = torch.linalg.lstsq(h1_aug, lg_tr_n.double()).solution  # [65, 2]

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

        # Exact 7x64 Jacobian normalized to physical shift=1 at decision boundary (so (J delta)_j = 1 <=> boundary!)
        m0_abs = np.maximum(np.abs(margins_sp["train"]), 1e-4)
        grads = []
        for j in range(7):
            v = base_vec.detach().clone().requires_grad_(True)
            ob = int(y_e0[j])
            sub = model.forward_with_ent0(seqs_0["train"][rels_0["train"] == j], v)
            (((sub[:, 1 - ob] - sub[:, ob]).mean()) / float(m0_abs[j])).backward()
            grads.append(v.grad.detach().double().cpu().numpy())
        j_mat = np.stack(grads, axis=0)  # [7, 64]
        gram_phys = j_mat @ j_mat.T

        preedit = e24.score_blind_predictors_7x7(
            gram_raw=gram_phys,
            margins_train=margins_sp["train"].tolist(),
            final_flip_logp=fin_lp_tr,
            lens_flip_logp=lens_lp_tr,
            structure=st,
            masks=e24.MASKS_SCHUR,
            known_P_cheaper_in_L=False,
            margins_already_divided_in_gram=True,
        )
        # Add exact two-sided equality Schur QP in physical units
        qp_eq_p = solve_two_sided_qp_exact(gram_phys, e24.MASKS_SCHUR["P"], eps_pres=0.0)
        qp_eq_q = solve_two_sided_qp_exact(gram_phys, e24.MASKS_SCHUR["Q"], eps_pres=0.0)
        preedit["pair_scores_P_cheaper"]["QP_phys_twosided"] = float(qp_eq_q - qp_eq_p)
        preedit["pair_signs_P_cheaper"]["QP_phys_twosided"] = 1 if (qp_eq_q - qp_eq_p) > 1e-12 else (-1 if (qp_eq_q - qp_eq_p) < -1e-12 else 0)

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

        # Build coordinate rankings for sumgrad_topk and contrast_topk
        jobs_sum, sups_sum, t_sum = [], [], []
        jobs_con, sups_con, t_con = [], [], []
        sumgrad_k8_preds = {}
        for m_name, t_idx in e24.MASKS_SCHUR.items():
            p_idx = [j for j in range(7) if j not in t_idx]
            g_sum = j_mat[list(t_idx)].sum(axis=0)
            g_pres_rms = np.sqrt(np.mean(j_mat[p_idx] ** 2, axis=0) + 1e-4 * float(np.mean(j_mat ** 2)))
            ord_sum = np.argsort(-np.abs(g_sum), kind="stable")
            ord_con = np.argsort(-(np.abs(g_sum) / g_pres_rms), kind="stable")
            tm = [1.0 if j in t_idx else 0.0 for j in range(7)]

            # Subspace-restricted Jacobian at K=8 under sumgrad selection
            j_sub8 = j_mat[:, ord_sum[:8]]
            gr_sub8 = j_sub8 @ j_sub8.T
            sumgrad_k8_preds[m_name] = e24.solve_box_slack_qp_exact(gr_sub8, t_idx, tau_preserved=0.0, ridge=1e-3)

            for bk in BUDGETS_E28:
                sv1 = np.zeros(64, dtype=np.float32)
                sv1[ord_sum[:bk]] = 1.0
                jobs_sum.append((m_name, bk))
                sups_sum.append(sv1)
                t_sum.append(tm)

                sv2 = np.zeros(64, dtype=np.float32)
                sv2[ord_con[:bk]] = 1.0
                jobs_con.append((m_name, bk))
                sups_con.append(sv2)
                t_con.append(tm)

        preedit["pair_scores_P_cheaper"]["QP_phys_subspace_K8"] = float(sumgrad_k8_preds["Q"] - sumgrad_k8_preds["P"])
        preedit["pair_signs_P_cheaper"]["QP_phys_subspace_K8"] = (
            1 if (sumgrad_k8_preds["Q"] - sumgrad_k8_preds["P"]) > 1e-12 else (-1 if (sumgrad_k8_preds["Q"] - sumgrad_k8_preds["P"]) < -1e-12 else 0)
        )

        ed_sum_onesided = run_batched_masked_editor(batched_shifts, base_vec, jobs_sum, sups_sum, t_sum, e24.MASKS_SCHUR, False, 0.0, valid)
        ed_sum_twosided = run_batched_masked_editor(batched_shifts, base_vec, jobs_sum, sups_sum, t_sum, e24.MASKS_SCHUR, True, 0.0, valid)
        ed_con_onesided = run_batched_masked_editor(batched_shifts, base_vec, jobs_con, sups_con, t_con, e24.MASKS_SCHUR, False, 0.0, valid)

        # Common random K=24 masks (8 shared masks where P and Q optimize over the EXACT SAME random coordinates!)
        rm_rng = np.random.default_rng(770000 + seed * 10 + st_off)
        jobs_rnd, sups_rnd, t_rnd = [], [], []
        rnd_qp_scores = []
        rnd_r_scores = []
        for r_i in range(8):
            cols_r = np.sort(rm_rng.choice(64, size=24, replace=False))
            sv_r = np.zeros(64, dtype=np.float32)
            sv_r[cols_r] = 1.0
            j_sub = j_mat[:, cols_r]
            gr_sub = j_sub @ j_sub.T
            dg_sub = np.maximum(np.diag(gr_sub), 1e-18)
            hu_sub = gr_sub * np.outer(1.0 / np.sqrt(dg_sub), 1.0 / np.sqrt(dg_sub))
            np.fill_diagonal(hu_sub, 1.0)
            qp_p_r = e24.solve_box_slack_qp_exact(gr_sub, e24.MASKS_SCHUR["P"], tau_preserved=0.0, ridge=1e-3)
            qp_q_r = e24.solve_box_slack_qp_exact(gr_sub, e24.MASKS_SCHUR["Q"], tau_preserved=0.0, ridge=1e-3)
            tp = np.array([1.0 if i in e24.MASKS_SCHUR["P"] else -1.0 for i in range(7)])
            tq = np.array([1.0 if i in e24.MASKS_SCHUR["Q"] else -1.0 for i in range(7)])
            rnd_qp_scores.append(float(qp_q_r - qp_p_r))
            rnd_r_scores.append(float((tp @ hu_sub @ tp) - (tq @ hu_sub @ tq)))
            for m_name, t_idx in e24.MASKS_SCHUR.items():
                jobs_rnd.append((m_name, r_i))
                sups_rnd.append(sv_r)
                t_rnd.append([1.0 if j in t_idx else 0.0 for j in range(7)])
        ed_rnd = run_batched_masked_editor(batched_shifts, base_vec, jobs_rnd, sups_rnd, t_rnd, e24.MASKS_SCHUR, False, 0.0, valid)
        common_mask_trials = []
        for r_i in range(8):
            rp = ed_rnd["edits"]["P"][r_i]
            rq = ed_rnd["edits"]["Q"][r_i]
            common_mask_trials.append({
                "mask_idx": r_i,
                "P_pass": rp["success"],
                "Q_pass": rq["success"],
                "P_l2_sq": rp["l2_sq"],
                "Q_l2_sq": rq["l2_sq"],
                "QP_phys_sub_P_cheaper": round(rnd_qp_scores[r_i], 6),
                "R_contrast_sub_P_cheaper": round(rnd_r_scores[r_i], 6),
            })

        # Note: K=64 row (index -1) in sumgrad_topk has all 64 coordinates active (sup_t == 1), so it IS the exact full-space minimum-norm editor!
        full_onesided = {mn: ed_sum_onesided["edits"][mn][-1] for mn in ("P", "Q")}
        full_twosided = {mn: ed_sum_twosided["edits"][mn][-1] for mn in ("P", "Q")}

        models_out.append({
            "seed": seed,
            "structure": st,
            "orbit_uid": rec_tbl["orbit_uid"],
            "rho_A": 0.25,
            "rho_B": rho_b,
            "base": {"valid": valid},
            "preedit": preedit,
            "editors": {
                "sumgrad_onesided_tau0": ed_sum_onesided,
                "sumgrad_twosided_eps0025": ed_sum_twosided,
                "contrast_onesided_tau0": ed_con_onesided,
                "full_space_K64_onesided": full_onesided,
                "full_space_K64_twosided": full_twosided,
                "common_random_K24_masks": common_mask_trials,
            },
        })

    return {
        "part": "e28a",
        "orbit_uid": rec_tbl["orbit_uid"],
        "orbit_sha256": rec_tbl["orbit_sha256"],
        "seed": seed,
        "tag": rec_tbl["tag"],
        "rho_A": 0.25,
        "rho_crit": 0.15625,
        "rho_B": rho_b,
        "L_sha256": rec_tbl["L_sha256"],
        "X_sha256": rec_tbl["X_sha256"],
        "protocol_lock_sha256": lock_sha,
        "code_sha256": code_sha,
        "models": models_out,
    }


def eval_e28b_partial_curve_seed(seed: int, dev: torch.device, code_sha: str, lock_sha: str) -> dict[str, Any]:
    """Evaluate generalized m-of-4 vs 4-of-4 curve (m in {1, 2, 3}, tau in {0.00, 0.25}) across 7 coupling tiers."""
    swaps = (0, 1, 2, 3, 4, 6, 8)
    mask_m = {
        "m1": (0,),
        "m2": (0, 1),
        "m3": (0, 1, 2),
        "q4": (0, 1, 2, 3),
    }
    tiers_out = []
    for m_swap in swaps:
        rng = np.random.default_rng(seed * 100 + m_swap)
        # 16 entities x 8 attributes: two 4-attribute blocks coupled in row 0..15, then m_swap neighbor column swaps
        z1 = np.array([0] * 8 + [1] * 8, dtype=np.int64)
        z2 = np.array(([0] * 4 + [1] * 4) * 2, dtype=np.int64)
        z1[1:] = z1[1:][rng.permutation(15)]
        z2[1:] = z2[1:][rng.permutation(15)]
        tbl = np.column_stack([z1, z1, z1, z1, z2, z2, z2, z2])
        for c in range(8):
            if m_swap > 0:
                idx_s = rng.choice(15, size=min(15, 2 * m_swap), replace=False) + 1
                tbl[idx_s, c] = tbl[idx_s[rng.permutation(len(idx_s))], c]
        pol = rng.integers(0, 2, size=8, dtype=np.int64)
        tbl = (tbl ^ pol[None, :]).astype(np.int64)

        rels = 16 + rng.permutation(8)
        grid = np.indices((16, 8, 4, 4)).reshape(4, -1).T
        ent_i, rel_j, c_a, c_b = grid.T
        seq = np.stack([ent_i, rels[rel_j], 24 + c_a, 28 + c_b], axis=1).astype(np.int64)
        fold = (c_a + c_b) % 4
        splits = {
            "train": (seq[fold < 2], ent_i[fold < 2], rel_j[fold < 2]),
            "dev": (seq[fold == 2], ent_i[fold == 2], rel_j[fold == 2]),
            "test": (seq[fold == 3], ent_i[fold == 3], rel_j[fold == 3]),
        }

        torch.manual_seed(249000 + seed * 20 + m_swap)
        model = SubwordResNet28(vocab=36, d_model=64, d_ff=192).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
        tr_rng = np.random.default_rng(349000 + seed * 20 + m_swap)
        x_tr = torch.from_numpy(splits["train"][0]).to(dev)
        y_tr = torch.from_numpy(tbl[splits["train"][1], splits["train"][2]]).long().to(dev)
        for _ in range(30):
            perm = torch.from_numpy(tr_rng.permutation(len(x_tr))).to(dev)
            for b_st in range(0, len(x_tr), 128):
                idx = perm[b_st : b_st + 128]
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(model.forward_with_ent0(x_tr[idx]), y_tr[idx]).backward()
                opt.step()
        model.eval().requires_grad_(False)

        base_vec = model.tok.weight[0].detach().clone()
        y_e0 = tbl[0]
        seqs_0, rels_0, margins_sp = {}, {}, {}
        for sp in ("train", "dev", "test"):
            xs, es, rs = splits[sp]
            x0 = torch.from_numpy(xs[es == 0]).to(dev)
            r0 = rs[es == 0]
            seqs_0[sp], rels_0[sp] = x0, r0
            with torch.no_grad():
                lg0 = model.forward_with_ent0(x0, base_vec).float()
                margins_sp[sp] = np.array(
                    [float((lg0[r0 == j, 1 - int(y_e0[j])] - lg0[r0 == j, int(y_e0[j])]).mean().item()) for j in range(8)],
                    dtype=np.float64,
                )
        valid = bool(np.all(margins_sp["dev"] < -0.5) and np.all(margins_sp["test"] < -0.5))
        m0_abs = np.maximum(np.abs(margins_sp["train"]), 1e-4)
        grads = []
        for j in range(8):
            v = base_vec.detach().clone().requires_grad_(True)
            ob = int(y_e0[j])
            sub = model.forward_with_ent0(seqs_0["train"][rels_0["train"] == j], v)
            (((sub[:, 1 - ob] - sub[:, ob]).mean()) / float(m0_abs[j])).backward()
            grads.append(v.grad.detach().double().cpu().numpy())
        j_mat = np.stack(grads, axis=0)
        gr_phys = j_mat @ j_mat.T
        dg = np.maximum(np.diag(gr_phys), 1e-18)
        hu = gr_phys * np.outer(1.0 / np.sqrt(dg), 1.0 / np.sqrt(dg))
        np.fill_diagonal(hu, 1.0)
        emp_within = float(np.mean([hu[i, j] for i in range(4) for j in range(4) if i < j]))
        emp_between = float(np.mean([abs(hu[i, j]) for i in range(4) for j in range(4, 8)]))

        old_t = torch.tensor([int(y_e0[j]) for j in range(8)], dtype=torch.long, device=dev)
        opp_t = 1 - old_t
        rel_t = {sp: torch.from_numpy(rels_0[sp]).long().to(dev) for sp in ("train", "dev", "test")}
        m0_t = {sp: torch.from_numpy(margins_sp[sp]).float().to(dev) for sp in ("train", "dev", "test")}
        m0_abs_t = {sp: torch.clamp(m0_t[sp].abs(), min=1e-4) for sp in ("train", "dev", "test")}

        def batched_shifts8(cvecs: torch.Tensor, sp: str) -> torch.Tensor:
            x_sp, r_sp = seqs_0[sp], rel_t[sp]
            lg = model.forward_with_ent0(x_sp.unsqueeze(0).expand(cvecs.shape[0], -1, -1), ent0_override=cvecs).float()
            return torch.stack(
                [((lg[:, r_sp == j, opp_t[j]] - lg[:, r_sp == j, old_t[j]]).mean(dim=1) - m0_t[sp][j]) / m0_abs_t[sp][j] for j in range(8)],
                dim=1,
            )

        jobs_b, sups_b, t_b = [], [], []
        for mn, t_idx in mask_m.items():
            ord_c = np.argsort(-np.abs(j_mat[list(t_idx)].sum(axis=0)), kind="stable")
            tm = [1.0 if j in t_idx else 0.0 for j in range(8)]
            for bk in BUDGETS_E28:
                sv = np.zeros(64, dtype=np.float32)
                sv[ord_c[:bk]] = 1.0
                jobs_b.append((mn, bk))
                sups_b.append(sv)
                t_b.append(tm)

        by_tau = {}
        for tau_v in (0.0, 0.25):
            qp_unit_m = {mn: e24.solve_box_slack_qp_exact(hu, t_idx, tau_preserved=tau_v) for mn, t_idx in mask_m.items()}
            qp_phys_m = {mn: e24.solve_box_slack_qp_exact(gr_phys, t_idx, tau_preserved=tau_v) for mn, t_idx in mask_m.items()}
            ed_t = run_batched_masked_editor(batched_shifts8, base_vec, jobs_b, sups_b, t_b, mask_m, False, tau_v, valid)
            full_k64 = {mn: ed_t["edits"][mn][-1] for mn in mask_m}
            by_tau[f"{tau_v:.2f}"] = {
                "qp_unit": qp_unit_m,
                "qp_phys": qp_phys_m,
                "ranks": ed_t["ranks"],
                "full_K64_l2_sq": {mn: full_k64[mn]["l2_sq"] for mn in mask_m},
                "full_K64_pass": {mn: full_k64[mn]["success"] for mn in mask_m},
            }

        tiers_out.append({
            "m_swap": int(m_swap),
            "valid": valid,
            "emp_within_cos_b1": round(emp_within, 6),
            "emp_between_abs_cos": round(emp_between, 6),
            "by_tau": by_tau,
        })

    return {
        "part": "e28b",
        "seed": int(seed),
        "protocol_lock_sha256": lock_sha,
        "code_sha256": code_sha,
        "tiers": tiers_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("dev", "main"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    lock_sha = e24.verify_protocol_lock(HERE)
    code_sha = e24.sha256_file(Path(__file__))
    e24.configure_determinism(strict=True)
    e24.verify_exclusive_gpus()
    dev = torch.device("cuda:0")
    args.out.mkdir(parents=True, exist_ok=True)

    tbl_bundle = json.loads((HERE / "tables_p24.json").read_text(encoding="utf-8"))
    schur_records = tbl_bundle["e28_dev"] if args.phase == "dev" else tbl_bundle["e28_main"]
    curve_seeds = [249001] if args.phase == "dev" else list(range(249101, 249121))

    if args.phase == "dev":
        aa_path = args.out / "e28_aa.json"
        if not aa_path.exists():
            h1a = e24.canonical_hash(eval_e28a_schur_pair(schur_records[0], dev, code_sha, lock_sha))
            h2a = e24.canonical_hash(eval_e28a_schur_pair(schur_records[0], dev, code_sha, lock_sha))
            assert h1a == h2a, f"E28-A A/A mismatch: {h1a} != {h2a}"
            h1b = e24.canonical_hash(eval_e28b_partial_curve_seed(curve_seeds[0], dev, code_sha, lock_sha))
            h2b = e24.canonical_hash(eval_e28b_partial_curve_seed(curve_seeds[0], dev, code_sha, lock_sha))
            assert h1b == h2b, f"E28-B A/A mismatch: {h1b} != {h2b}"
            e24.save_json(aa_path, {"passed": True, "hashes_e28a": [h1a, h2a], "hashes_e28b": [h1b, h2b], "protocol_lock_sha256": lock_sha, "code_sha256": code_sha})
            e24.report_metric(e28_aa_passed=1)
            print(f"[E28 A/A PASSED] e28a={h1a[:16]} e28b={h1b[:16]}", flush=True)

    for rec_t in schur_records:
        sd = int(rec_t["seed"])
        dst = args.out / f"e28a_{args.phase}_{sd}.json"
        if not dst.exists():
            t0 = time.monotonic()
            res = eval_e28a_schur_pair(rec_t, dev, code_sha, lock_sha)
            dt = round(time.monotonic() - t0, 2)
            res["seconds"] = dt
            e24.save_json(dst, res)
            ml, mx = res["models"]
            g1 = 0.5 * ((ml["editors"]["sumgrad_onesided_tau0"]["ranks"]["P"] - ml["editors"]["sumgrad_onesided_tau0"]["ranks"]["Q"]) + (mx["editors"]["sumgrad_onesided_tau0"]["ranks"]["Q"] - mx["editors"]["sumgrad_onesided_tau0"]["ranks"]["P"]))
            g2 = 0.5 * ((ml["editors"]["sumgrad_twosided_eps0025"]["ranks"]["P"] - ml["editors"]["sumgrad_twosided_eps0025"]["ranks"]["Q"]) + (mx["editors"]["sumgrad_twosided_eps0025"]["ranks"]["Q"] - mx["editors"]["sumgrad_twosided_eps0025"]["ranks"]["P"]))
            e24.report_metric(part="e28a", seed=sd, rho_B=res["rho_B"], onesided_gap=g1, twosided_gap=g2, seconds=dt)
            print(f"[E28-A {args.phase}] {res['orbit_uid']} rho_B={res['rho_B']:.2f} rank_gap(1s={g1:+.2f}, 2s={g2:+.2f}) ({dt}s)", flush=True)

    for c_sd in curve_seeds:
        dst = args.out / f"e28b_{args.phase}_{c_sd}.json"
        if not dst.exists():
            t0 = time.monotonic()
            res = eval_e28b_partial_curve_seed(c_sd, dev, code_sha, lock_sha)
            dt = round(time.monotonic() - t0, 2)
            res["seconds"] = dt
            e24.save_json(dst, res)
            e24.report_metric(part="e28b", seed=c_sd, seconds=dt)
            print(f"[E28-B {args.phase}] seed={c_sd} (7 tiers x 4 masks x 2 taus) ({dt}s)", flush=True)


if __name__ == "__main__":
    main()
