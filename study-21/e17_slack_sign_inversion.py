"""E17 (Series P21): Separation of Equal-Cardinality Subadditivity (3 vs. 2+1) from Whole-vs.-Part Sign Inversion (3 vs. 1)
Across Explicit Preserved-Margin Slack Tolerances tau in {0.00, 0.25, 0.50}.

Trains 200 controlled 2-layer contextual residual MLP models with token embeddings (TwoBlockResNet, no attention;
20 paired L/X world seeds x 5 symmetric coupling tiers m_swap in {0, 2, 4, 6, 8} across 32 entities x 8 binary attributes),
records full 8x8 normalized logit-margin Gram matrices and empirical within/between-block cosine distributions BEFORE editing,
and evaluates BOTH:
  (1) Exact box-constrained minimum-norm quadratic cost C_tau(T) on measured H_unit (via exact 2^8 = 256 active-set KKT solver), and
  (2) Empirical nonlinear discrete top-K sum-gradient entity-0 coordinate editing on held-out test logit margins
under explicit preserved-margin slack tolerances tau in {0.00, 0.25, 0.50}.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import common21 as c21

HERE = Path(__file__).resolve().parent
DEV_SEEDS = [212001, 212002]
MAIN_SEEDS = list(range(212101, 212121))
SWAP_TIERS = (0, 2, 4, 6, 8)
TAUS = (0.00, 0.25, 0.50)
BUDGETS_K = (1, 2, 4, 8, 16, 32)
SNAP_STEPS = (8, 16, 28, 44, 64)
MASKS_8 = {
    "P": (0, 1, 2),
    "Q": (0, 3, 4),
    "S": (0,),
}


def analytic_equicorr_costs(q: int, rho: float, tau: float) -> tuple[float, float]:
    """Closed-form idealized equicorrelated block cost c(q) and slack-relaxed single-target cost c_tau(1)."""
    c_q = float(q / (1.0 + (q - 1) * rho))
    over = max(rho - tau, 0.0)
    c_1 = float(1.0 + (q - 1) * (over * over) / ((1.0 - rho) * (1.0 + (q - 1) * rho)))
    return c_1, c_q


def solve_box_slack_qp(h_unit: np.ndarray, target_idx: tuple[int, ...], tau: float, ridge: float = 1e-6) -> float:
    """Solve min_{alpha} ||alpha||_2^2  s.t.  (G alpha)_i >= 1 (i in T),  (G alpha)_j <= tau (j not in T)
    where H = G G^T + ridge I in R^{8x8}.
    Dual formulation: with s_i = +1 (i in T), s_j = -1 (j not in T), b_i = 1 (i in T), b_j = -tau (j not in T),
    constraints are S G alpha >= b, so dual is max_{lam >= 0}  2 b^T lam - lam^T (S H S) lam,
    and optimal primal norm squared equals lam*^T (S H S) lam* = b^T lam*.
    Solved by exact KKT enumeration over all 2^n (256 for n=8) active constraint subsets with dual non-negativity,
    primal feasibility, and complementarity checks."""
    h_arr = np.asarray(h_unit, dtype=np.float64)
    n = h_arr.shape[0]
    t_set = set(target_idx)
    s_vec = np.array([1.0 if i in t_set else -1.0 for i in range(n)], dtype=np.float64)
    b_vec = np.array([1.0 if i in t_set else -float(tau) for i in range(n)], dtype=np.float64)
    h_reg = h_arr + ridge * np.eye(n, dtype=np.float64)
    q_mat = (s_vec[:, None] * h_reg) * s_vec[None, :]

    best_val = None
    for mask in range(1 << n):
        if mask == 0:
            cand = np.zeros(n, dtype=np.float64)
        else:
            idx = np.array([i for i in range(n) if (mask >> i) & 1], dtype=np.int64)
            try:
                sol = np.linalg.solve(q_mat[np.ix_(idx, idx)], b_vec[idx])
            except np.linalg.LinAlgError:
                continue
            if float(np.min(sol)) < -1e-9:
                continue
            cand = np.zeros(n, dtype=np.float64)
            cand[idx] = np.maximum(sol, 0.0)
        lhs = q_mat @ cand
        if bool(np.all(lhs >= b_vec - 1e-8)):
            comp = float(np.max(cand * np.maximum(lhs - b_vec, 0.0)))
            if comp <= 1e-6:
                val = float(cand @ q_mat @ cand)
                if best_val is None or val < best_val:
                    best_val = val
    assert best_val is not None, "Exact 2^n KKT QP solver found no feasible active subset"
    return best_val


def verify_analytic_qp_identity() -> None:
    """Startup unit test verifying solve_box_slack_qp reproduces Audit-v2 Page 4 exact formula across rho and tau."""
    for q in (3, 4):
        for rho in (0.10, 0.30, 0.50, 0.625, 0.75, 0.85):
            h = rho * np.ones((q + 3, q + 3), dtype=np.float64)
            for i in range(q + 3):
                for j in range(q + 3):
                    if (i < q) != (j < q):
                        h[i, j] = 0.0
            np.fill_diagonal(h, 1.0)
            for tau in (0.00, 0.25, 0.40, 0.50):
                c1_num = solve_box_slack_qp(h, (0,), tau=tau, ridge=1e-12)
                cq_num = solve_box_slack_qp(h, tuple(range(q)), tau=tau, ridge=1e-12)
                c1_th, cq_th = analytic_equicorr_costs(q, rho, tau)
                assert abs(c1_num - c1_th) < 1e-6, f"QP c_tau(1) mismatch q={q} rho={rho} tau={tau}: {c1_num} vs {c1_th}"
                assert abs(cq_num - cq_th) < 1e-6, f"QP c(q) mismatch q={q} rho={rho} tau={tau}: {cq_num} vs {cq_th}"


def build_two_block_world(seed: int, m_swap: int):
    """32 entities x 8 attributes: block A {0,1,2}, block B {3,4,5}, controls {6,7}.
    4,096 unique 4-token sequences split into train (2048), dev (1024), test (1024)."""
    assert m_swap in SWAP_TIERS
    rng = np.random.default_rng(seed)
    states = rng.permutation(np.arange(32) % 8)
    a, b, c = states % 2, (states // 2) % 2, states // 4
    d = rng.permutation(np.arange(32) % 2)
    x0, y0, z0, w0 = rng.integers(2, size=4)
    target = np.array([x0, y0, 1 - y0, y0, 1 - y0, x0 ^ 1, z0, w0], dtype=np.int64)
    l = np.column_stack([a, a, a, b, b, b, c, d]).astype(np.int64)
    l = l ^ l[0] ^ target

    if m_swap > 0:
        srng = np.random.default_rng(seed + 880000 + 47 * m_swap)
        for col in (1, 2, 4, 5):
            zeros = np.where(l[1:, col] == 0)[0] + 1
            ones = np.where(l[1:, col] == 1)[0] + 1
            assert len(zeros) >= 15 and len(ones) >= 15
            p0 = srng.choice(zeros, size=m_swap, replace=False)
            p1 = srng.choice(ones, size=m_swap, replace=False)
            l[p0, col] = 1
            l[p1, col] = 0

    x_tbl = l[:, [0, 3, 4, 1, 2, 5, 6, 7]].copy()
    assert np.array_equal(l[0], x_tbl[0]) and np.array_equal(l[0], target)
    assert np.all(l.sum(axis=0) == 16) and np.all(x_tbl.sum(axis=0) == 16)
    assert np.array_equal((2 * l - 1) @ (2 * l - 1).T, (2 * x_tbl - 1) @ (2 * x_tbl - 1).T)

    rels = 32 + rng.permutation(8)
    grid = np.indices((32, 8, 4, 4)).reshape(4, -1).T
    ent_i, rel_j, c_a, c_b = grid.T
    seq = np.stack([ent_i, rels[rel_j], 40 + c_a, 44 + c_b], axis=1).astype(np.int64)
    fold = (c_a + c_b) % 4
    splits = {}
    for sp_name, mask in (("train", fold < 2), ("dev", fold == 2), ("test", fold == 3)):
        splits[sp_name] = (seq[mask], ent_i[mask], rel_j[mask])
    assert [len(splits[k][0]) for k in ("train", "dev", "test")] == [2048, 1024, 1024]

    s_l = 2 * l.astype(np.float64) - 1.0
    corr = (s_l.T @ s_l) / 32.0
    tbl_rho = float((corr[0, 1] + corr[0, 2] + corr[1, 2]) / 3.0)
    return {"L": l, "X": x_tbl, "splits": splits, "table_rho": tbl_rho}


class TwoBlockResNet(nn.Module):
    """Controlled 2-layer contextual residual MLP with token embeddings (no self-attention) over 4-token queries."""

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

    def forward_with_ent0_vec(self, x_seq: torch.Tensor, ent0_override: torch.Tensor | None = None) -> torch.Tensor:
        emb = self.tok(x_seq)  # [B, 4, D]
        if ent0_override is not None:
            # Replace token 0 embedding rows smoothly via functional broadcast
            is_e0 = (x_seq == 0).unsqueeze(-1).to(emb.dtype)
            if ent0_override.ndim == 1:
                emb = emb * (1.0 - is_e0) + is_e0 * ent0_override.view(1, 1, -1)
            else:
                # Batched candidate evaluation: x_seq is [C, N, 4], ent0_override is [C, D]
                emb = emb * (1.0 - is_e0) + is_e0 * ent0_override[:, None, None, :]
        h0 = emb + self.pos
        flat = h0.reshape(*h0.shape[:-2], -1)
        h1 = h0[..., 0, :] + self.fc2(F.gelu(self.fc1(self.ln1(flat))))
        h2 = h1 + self.ff2(F.gelu(self.ff1(self.ln2(h1))))
        return self.head(h2)


def fit_world_model(seed: int, m_swap: int, structure: str, splits: dict, table: np.ndarray, device: torch.device) -> tuple[TwoBlockResNet, dict]:
    st_off = 0 if structure == "L" else 1
    torch.manual_seed(130000 + seed * 20 + m_swap * 2 + st_off)
    model = TwoBlockResNet(vocab=48, d_model=64, d_ff=192).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
    rng = np.random.default_rng(180000 + seed * 20 + m_swap * 2 + st_off)

    x_tr = torch.from_numpy(splits["train"][0]).to(device)
    y_tr = torch.from_numpy(table[splits["train"][1], splits["train"][2]]).long().to(device)
    x_dv = torch.from_numpy(splits["dev"][0]).to(device)
    e_dv = splits["dev"][1]
    y_dv = torch.from_numpy(table[e_dv, splits["dev"][2]]).long().to(device)
    x_te = torch.from_numpy(splits["test"][0]).to(device)
    e_te = splits["test"][1]
    y_te = torch.from_numpy(table[e_te, splits["test"][2]]).long().to(device)

    for _ in range(24):
        perm = torch.from_numpy(rng.permutation(len(x_tr))).to(device)
        for start in range(0, len(x_tr), 128):
            idx = perm[start : start + 128]
            opt.zero_grad(set_to_none=True)
            logits = model.forward_with_ent0_vec(x_tr[idx])
            loss = F.cross_entropy(logits, y_tr[idx])
            loss.backward()
            opt.step()

    model.eval().requires_grad_(False)
    with torch.no_grad():
        pred_dv = model.forward_with_ent0_vec(x_dv).argmax(dim=-1)
        pred_te = model.forward_with_ent0_vec(x_te).argmax(dim=-1)
        dv_e0 = float((pred_dv[e_dv == 0] == y_dv[e_dv == 0]).float().mean().item())
        te_e0 = float((pred_te[e_te == 0] == y_te[e_te == 0]).float().mean().item())
        te_all = float((pred_te == y_te).float().mean().item())
        # Verify strict non-target invariance under entity-0 token perturbation
        pert = -model.tok.weight[0].detach()
        same_nontarget = bool(torch.equal(
            model.forward_with_ent0_vec(x_te)[e_te != 0],
            model.forward_with_ent0_vec(x_te, ent0_override=pert)[e_te != 0],
        ))
        assert same_nontarget
    return model, {
        "dev_target_acc": dv_e0,
        "test_target_acc": te_e0,
        "test_all_acc": te_all,
        "valid": bool(dv_e0 == 1.0 and te_e0 == 1.0),
    }


def extract_ent0_jacobian_and_margins(model: TwoBlockResNet, splits: dict, y_ent0: np.ndarray, device: torch.device):
    """Extract flip-oriented Jacobian J [8, 64] wrt entity-0 embedding vector and baseline margins on train/dev/test."""
    base_vec = model.tok.weight[0].detach().clone()
    margins_by_split = {}
    seqs_by_split = {}
    rels_by_split = {}
    for sp in ("train", "dev", "test"):
        xs, es, rs = splits[sp]
        x0 = torch.from_numpy(xs[es == 0]).to(device)
        r0 = rs[es == 0]
        seqs_by_split[sp] = x0
        rels_by_split[sp] = r0
        with torch.no_grad():
            logits = model.forward_with_ent0_vec(x0, base_vec)
            # Flip-directed margin: logit(opposite) - logit(old) (negative when base prediction is correct)
            m_vals = []
            for j in range(8):
                old_b = int(y_ent0[j])
                opp_b = 1 - old_b
                sub = logits[r0 == j]
                m_vals.append(float((sub[:, opp_b] - sub[:, old_b]).mean().item()))
            margins_by_split[sp] = np.array(m_vals, dtype=np.float64)

    # Exact autograd Jacobian of normalized flip shift delta_j = (m_j(theta) - m_j(theta_0)) / |m_j(theta_0)| on train
    x_tr0 = seqs_by_split["train"]
    r_tr0 = rels_by_split["train"]
    m0_tr_abs = np.maximum(np.abs(margins_by_split["train"]), 1e-4)
    grads = []
    for j in range(8):
        v = base_vec.detach().clone().requires_grad_(True)
        old_b = int(y_ent0[j])
        opp_b = 1 - old_b
        sub = model.forward_with_ent0_vec(x_tr0[r_tr0 == j], v)
        norm_shift = ((sub[:, opp_b] - sub[:, old_b]).mean()) / float(m0_tr_abs[j])
        norm_shift.backward()
        grads.append(v.grad.detach().double().cpu().numpy())
    j_mat = np.stack(grads, axis=0)  # [8, 64]
    norms = np.linalg.norm(j_mat, axis=1, keepdims=True)
    assert float(np.min(norms)) > 1e-10
    g_unit = j_mat / norms
    h_unit = g_unit @ g_unit.T
    np.fill_diagonal(h_unit, 1.0)
    return j_mat, h_unit, margins_by_split, seqs_by_split, rels_by_split


def run_nonlinear_slack_edits(
    model: TwoBlockResNet,
    j_mat: np.ndarray,
    margins_by_split: dict[str, np.ndarray],
    seqs_by_split: dict[str, torch.Tensor],
    rels_by_split: dict[str, np.ndarray],
    y_ent0: np.ndarray,
    device: torch.device,
    valid: bool,
) -> dict:
    """Evaluate discrete top-K coordinate Adam editing across K in {1,2,4,8,16,32} and continuous minimum-norm editing
    for all 3 masks (P={0,1,2}, Q={0,3,4}, S={0}) under each explicit slack tolerance tau in {0.00, 0.25, 0.50}."""
    base_vec = model.tok.weight[0].detach().clone()  # [64]
    d_dim = base_vec.shape[0]
    old_t = torch.tensor([int(y_ent0[j]) for j in range(8)], dtype=torch.long, device=device)
    opp_t = 1 - old_t

    rel_idx_t = {sp: torch.from_numpy(rels_by_split[sp]).long().to(device) for sp in ("train", "dev", "test")}
    m0_t = {sp: torch.from_numpy(margins_by_split[sp]).float().to(device) for sp in ("train", "dev", "test")}
    m0_abs_t = {sp: torch.clamp(m0_t[sp].abs(), min=1e-4) for sp in ("train", "dev", "test")}

    def batched_norm_shifts(cand_vecs: torch.Tensor, sp: str) -> torch.Tensor:
        # cand_vecs: [C, 64] -> returns delta [C, 8] where delta_{c,j} = (m_j(cand_c) - m_{j,0}) / |m_{j,0}|
        x_sp = seqs_by_split[sp]
        r_sp = rel_idx_t[sp]
        c_n = cand_vecs.shape[0]
        x_rep = x_sp.unsqueeze(0).expand(c_n, -1, -1)
        logits = model.forward_with_ent0_vec(x_rep, ent0_override=cand_vecs)  # [C, N_sp, 2]
        deltas = []
        for j in range(8):
            sub = logits[:, r_sp == j, :]
            mj = (sub[:, :, opp_t[j]] - sub[:, :, old_t[j]]).mean(dim=1)
            deltas.append((mj - m0_t[sp][j]) / m0_abs_t[sp][j])
        return torch.stack(deltas, dim=1)  # [C, 8]

    # Build batched candidate jobs: (mask_name, tau, k_budget_or_full)
    jobs = []
    supports = []
    is_target_rows = []
    tau_vals = []
    for m_name, t_idx in MASKS_8.items():
        # Coordinate ranking from initial sum of flip-directed gradients on T
        g_init = j_mat[list(t_idx)].sum(axis=0)
        coord_order = np.argsort(-np.abs(g_init), kind="stable")
        t_mask = [1.0 if j in t_idx else 0.0 for j in range(8)]
        for tau in TAUS:
            for k in BUDGETS_K:
                sup = np.zeros(d_dim, dtype=np.float32)
                sup[coord_order[:k]] = 1.0
                jobs.append((m_name, tau, k))
                supports.append(sup)
                is_target_rows.append(t_mask)
                tau_vals.append(float(tau))

    c_total = len(jobs)  # 3 * 3 * 6 = 54 parallel candidates!
    sup_t = torch.from_numpy(np.stack(supports, axis=0)).to(device)            # [54, 64]
    targ_t = torch.tensor(is_target_rows, dtype=torch.float32, device=device)  # [54, 8]
    pres_t = 1.0 - targ_t
    tau_t = torch.tensor(tau_vals, dtype=torch.float32, device=device).unsqueeze(1)  # [54, 1]

    z_vecs = base_vec.unsqueeze(0).repeat(c_total, 1).detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([z_vecs], lr=0.055)
    best_snaps = [None] * c_total

    for step in range(1, max(SNAP_STEPS) + 1):
        opt.zero_grad(set_to_none=True)
        d_tr = batched_norm_shifts(z_vecs, "train")  # [54, 8]
        # Margin-slack hinge objective: push targets >= 1.06, keep preserved <= max(tau - 0.03, -0.02)
        targ_hinge = F.relu(1.06 - d_tr) * targ_t
        pres_cap = tau_t - 0.025
        pres_hinge = F.relu(d_tr - pres_cap) * pres_t
        reg = 1e-4 * (z_vecs - base_vec.unsqueeze(0)).pow(2).sum(dim=1)
        loss = (targ_hinge.pow(2).sum(dim=1) + 1.5 * pres_hinge.pow(2).sum(dim=1) + reg).sum()
        loss.backward()
        with torch.no_grad():
            z_vecs.grad.mul_(sup_t)
        opt.step()
        with torch.no_grad():
            # Enforce exact support
            z_vecs.copy_(base_vec.unsqueeze(0) + (z_vecs - base_vec.unsqueeze(0)) * sup_t)

        if step in SNAP_STEPS:
            with torch.no_grad():
                d_dv = batched_norm_shifts(z_vecs, "dev").cpu().numpy()
                norms_sq = (z_vecs - base_vec.unsqueeze(0)).pow(2).sum(dim=1).cpu().numpy()
                vecs_np = z_vecs.detach().clone()
                for idx_c, (m_name, tau, k) in enumerate(jobs):
                    t_set = set(MASKS_8[m_name])
                    row_d = d_dv[idx_c]
                    min_targ = min(float(row_d[j]) for j in t_set)
                    max_pres = max(float(row_d[j]) for j in range(8) if j not in t_set)
                    ok_dv = (min_targ >= 1.0 - 1e-6) and (max_pres <= tau + 1e-6)
                    viol = max(0.0, 1.0 - min_targ) + max(0.0, max_pres - tau)
                    score_key = (1, -float(norms_sq[idx_c]), -step) if ok_dv else (0, -viol, -float(norms_sq[idx_c]), -step)
                    if best_snaps[idx_c] is None or score_key > best_snaps[idx_c][0]:
                        best_snaps[idx_c] = (score_key, vecs_np[idx_c].clone(), step, float(norms_sq[idx_c]), bool(ok_dv))

    with torch.no_grad():
        chosen_vecs = torch.stack([b[1] for b in best_snaps], dim=0)
        d_te = batched_norm_shifts(chosen_vecs, "test").cpu().numpy()

    out = {f"{tau:.2f}": {"edits": {}, "ranks": {}, "dev_selected_test": {}, "min_pass_l2_sq": {}} for tau in TAUS}
    for idx_c, (m_name, tau, k) in enumerate(jobs):
        tau_key = f"{tau:.2f}"
        _, _, step, norm_sq, ok_dv = best_snaps[idx_c]
        t_set = set(MASKS_8[m_name])
        row_te = d_te[idx_c]
        min_targ_te = min(float(row_te[j]) for j in t_set)
        max_pres_te = max(float(row_te[j]) for j in range(8) if j not in t_set)
        ok_te = bool(valid and (min_targ_te >= 1.0 - 1e-6) and (max_pres_te <= tau + 1e-6))
        out[tau_key]["edits"].setdefault(m_name, []).append({
            "k": int(k),
            "step": int(step),
            "l2_sq": round(norm_sq, 6),
            "dev_pass": bool(valid and ok_dv),
            "test_min_target_shift": round(min_targ_te, 5),
            "test_max_preserved_shift": round(max_pres_te, 5),
            "success": ok_te,
        })

    for tau in TAUS:
        tau_key = f"{tau:.2f}"
        for m_name in MASKS_8:
            rows = out[tau_key]["edits"][m_name]
            out[tau_key]["ranks"][m_name] = next((i for i, r in enumerate(rows) if r["success"]), len(BUDGETS_K))
            first_dv = next((i for i, r in enumerate(rows) if r["dev_pass"]), None)
            out[tau_key]["dev_selected_test"][m_name] = bool(first_dv is not None and rows[first_dv]["success"])
            pass_norms = [r["l2_sq"] for r in rows if r["success"]]
            out[tau_key]["min_pass_l2_sq"][m_name] = min(pass_norms) if pass_norms else None
    return out


def run_world_pair(seed: int, m_swap: int, device: torch.device) -> dict:
    world = build_two_block_world(seed, m_swap)
    models = []
    for st in ("L", "X"):
        tbl = world[st]
        model, base_info = fit_world_model(seed, m_swap, st, world["splits"], tbl, device)
        j_mat, h_unit, margins_by_split, seqs_by_split, rels_by_split = extract_ent0_jacobian_and_margins(
            model, world["splits"], tbl[0], device
        )
        coh_name, mix_name = ("P", "Q") if st == "L" else ("Q", "P")
        coh_idx = MASKS_8[coh_name]
        other_block_idx = (3, 4, 5) if st == "L" else (1, 2, 5)
        within_cos = [float(h_unit[i, j]) for i in coh_idx for j in coh_idx if i < j]
        between_cos = [abs(float(h_unit[i, j])) for i in coh_idx for j in other_block_idx]

        qp_by_tau = {}
        for tau in TAUS:
            tk = f"{tau:.2f}"
            qp_costs = {m_name: solve_box_slack_qp(h_unit, idx, tau=tau) for m_name, idx in MASKS_8.items()}
            qp_by_tau[tk] = {
                "costs": qp_costs,
                "eq_card_2plus1_minus_3": float(qp_costs[mix_name] - qp_costs[coh_name]),
                "whole_vs_part_1_minus_3": float(qp_costs["S"] - qp_costs[coh_name]),
            }

        nl_by_tau = run_nonlinear_slack_edits(
            model, j_mat, margins_by_split, seqs_by_split, rels_by_split, tbl[0], device, base_info["valid"]
        )
        models.append({
            "seed": int(seed),
            "m_swap": int(m_swap),
            "table_rho": world["table_rho"],
            "structure": st,
            "base": base_info,
            "gram_unit": np.round(h_unit, 6).tolist(),
            "emp_within_cos_mean": float(np.mean(within_cos)),
            "emp_within_cos_min": float(np.min(within_cos)),
            "emp_within_nonpositive": bool(np.min(within_cos) <= 0.0),
            "emp_between_abs_cos_mean": float(np.mean(between_cos)),
            "qp_by_tau": qp_by_tau,
            "nonlinear_by_tau": nl_by_tau,
        })
    return {
        "seed": int(seed),
        "m_swap": int(m_swap),
        "table_rho": world["table_rho"],
        "models": models,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("dev", "main"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    lock_sha = c21.verify_protocol_lock(HERE)
    verify_analytic_qp_identity()
    c21.configure_determinism(4)
    assert torch.cuda.device_count() == 1
    device = torch.device("cuda:0")
    print("E17 analytic QP unit tests passed; lock:", lock_sha[:12], flush=True)

    seeds = DEV_SEEDS if args.phase == "dev" else MAIN_SEEDS
    for sd in seeds:
        for ms in SWAP_TIERS:
            _ = build_two_block_world(sd, ms)

    args.out.mkdir(parents=True, exist_ok=True)
    done_count = 0
    for idx_s, seed in enumerate(seeds, 1):
        out_path = args.out / f"e17_{args.phase}_{seed}.json"
        if out_path.exists() and args.phase == "main":
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            if prev.get("seed") == seed and prev.get("protocol_lock_sha256") == lock_sha:
                print(f"[E17 skip existing] {seed}", flush=True)
                continue

        t0 = time.monotonic()
        tiers_out = []
        for ms in SWAP_TIERS:
            pair_res = run_world_pair(seed, ms, device)
            tiers_out.append(pair_res)
            done_count += 1

        if args.phase == "dev" and idx_s == 1:
            rep = run_world_pair(seed, SWAP_TIERS[0], device)
            h1, h2 = c21.canonical_hash(tiers_out[0]), c21.canonical_hash(rep)
            c21.save_json(args.out / "e17_aa.json", {"passed": h1 == h2, "seed": seed, "hashes": [h1, h2]})
            assert h1 == h2, f"E17 A/A failed: {h1} != {h2}"
            c21.report_metric(e17_aa_passed=1)
            print(f"[E17 A/A PASSED] {h1}", flush=True)

        dt = round(time.monotonic() - t0, 2)
        rec = {
            "seed": int(seed),
            "phase": args.phase,
            "protocol_lock_sha256": lock_sha,
            "code_sha256": c21.sha256_file(Path(__file__)),
            "seconds": dt,
            "tiers": tiers_out,
        }
        c21.save_json(out_path, rec)
        # Log quick summary across extremes m_swap=0 vs m_swap=8 at tau=0.00 and tau=0.50
        t_hi = tiers_out[0]["models"][0]
        t_lo = tiers_out[-1]["models"][0]
        c21.report_metric(
            seed=seed,
            hi_rho=round(t_hi["emp_within_cos_mean"], 4),
            lo_rho=round(t_lo["emp_within_cos_mean"], 4),
            hi_1m3_t0=round(t_hi["qp_by_tau"]["0.00"]["whole_vs_part_1_minus_3"], 4),
            hi_1m3_t50=round(t_hi["qp_by_tau"]["0.50"]["whole_vs_part_1_minus_3"], 4),
            seconds=dt,
        )
        print(
            f"[E17 {args.phase}] seed={seed} rho(hi->lo)={t_hi['emp_within_cos_mean']:.3f}->{t_lo['emp_within_cos_mean']:.3f} "
            f"QP(1-3,t0)={t_hi['qp_by_tau']['0.00']['whole_vs_part_1_minus_3']:+.3f}->"
            f"{t_lo['qp_by_tau']['0.00']['whole_vs_part_1_minus_3']:+.3f} ({dt}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
