"""E26 (Series P23): Prospective Schur-Complement Inverse-Gram Sign-Flip vs. Constant Contrast R(z)
at Strict Zero Preserved-Margin Drift (tau = 0.00) and Exact Unseen (0, 0) Distance-(1, 1) Profile Familiarity.

Evaluates 32 non-permutation-equivalent 16x7 L/X binary world pairs (64 SubwordSchurNet contextual residual MLPs with
token embeddings, d_model=64, no self-attention):
  - 16 L/X pairs (32 models) at sub-critical rho_B = 0.00 < rho_crit = 0.15625 (rho_A = 0.25):
      * C_unit(z) predicts incomplete 3-of-4 (P in L, Q in X) is CHEAPER than complete 3-of-3 (Q in L, P in X),
        whereas R_contrast, known_block, and min_max_preserved_cos ALL predict complete 3-of-3 is cheaper!
  - 16 L/X pairs (32 models) at super-critical rho_B = 0.25 > rho_crit = 0.15625 (rho_A = 0.25):
      * C_unit(z) FLIPS SIGN and predicts complete 3-of-3 is CHEAPER, agreeing with R_contrast while within_cos is tied (0.25 == 0.25)!
  - Every table has 16 unique rows, exact zero cross-block correlation, 0 neighbor copies for both edits,
    min Hamming distance 1 for both edits, and exact 1 neighbor at distance 1 for both edits.
  - Top-K sum-gradient entity-0 coordinate Adam editing over K in {1, 2, 4, 8, 12, 16, 24, 32, 48, 64} up to full d_model=64
    at strict zero preserved-margin drift (tau = 0.00) so BOTH edits succeed on the discrete budget grid.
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

import engine23 as e23

HERE = Path(__file__).resolve().parent
BUDGETS_E26 = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64)
SNAP_STEPS_E26 = (16, 32, 48, 72, 96, 120)


def solve_box_slack_qp_exact_7(h_unit: np.ndarray, target_idx: tuple[int, ...], tau: float = 0.0, ridge: float = 1e-6) -> float:
    """Exact 2^7 = 128 active-set KKT solver for min ||alpha||_2^2 s.t. (G alpha)_T >= 1, (G alpha)_{not T} <= tau."""
    h_arr = np.asarray(h_unit, dtype=np.float64)
    n = h_arr.shape[0]
    t_set = set(target_idx)
    s_vec = np.array([1.0 if i in t_set else -1.0 for i in range(n)], dtype=np.float64)
    b_vec = np.array([1.0 if i in t_set else -float(tau) for i in range(n)], dtype=np.float64)
    q_mat = (s_vec[:, None] * (h_arr + ridge * np.eye(n, dtype=np.float64))) * s_vec[None, :]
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
    assert best_val is not None
    return best_val


class SubwordSchurNet26(nn.Module):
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


def eval_e26_pair(rec_tbl: dict[str, Any], dev: torch.device, code_sha: str, lock_sha: str) -> dict[str, Any]:
    seed = int(rec_tbl["seed"])
    rho_b = float(rec_tbl["rho_B"])
    l_np = np.array(rec_tbl["L"], dtype=np.int64)
    x_np = np.array(rec_tbl["X"], dtype=np.int64)
    assert hashlib.sha256(json.dumps(l_np.tolist(), separators=(",", ":")).encode("utf-8")).hexdigest() == rec_tbl["L_sha256"]
    assert hashlib.sha256(json.dumps(x_np.tolist(), separators=(",", ":")).encode("utf-8")).hexdigest() == rec_tbl["X_sha256"]

    rng_s = np.random.default_rng(seed + 4400)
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
        torch.manual_seed(236000 + seed * 10 + st_off)
        model = SubwordSchurNet26(vocab=32, d_model=64, d_ff=192).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
        tr_rng = np.random.default_rng(336000 + seed * 10 + st_off)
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

        preedit = e23.score_blind_predictors_7x7(
            gram_raw=gram_raw,
            margins_train=margins_sp["train"].tolist(),
            final_flip_logp=fin_lp_tr,
            lens_flip_logp=fin_lp_tr,
            structure=st,
            masks=e23.MASKS_SCHUR,
            known_P_cheaper_in_L=False,
        )
        h_unit = np.asarray(preedit["gram_unit"], dtype=np.float64)
        qp_p = solve_box_slack_qp_exact_7(h_unit, e23.MASKS_SCHUR["P"], tau=0.0)
        qp_q = solve_box_slack_qp_exact_7(h_unit, e23.MASKS_SCHUR["Q"], tau=0.0)
        preedit["qp_tau0_P"] = qp_p
        preedit["qp_tau0_Q"] = qp_q
        preedit["pair_scores_P_cheaper"]["qp_tau0"] = float(qp_q - qp_p)
        preedit["pair_signs_P_cheaper"]["qp_tau0"] = 1 if (qp_q - qp_p) > 1e-12 else (-1 if (qp_q - qp_p) < -1e-12 else 0)

        # Batched zero-drift (tau = 0.00) top-K sum-gradient coordinate Adam editor across K in BUDGETS_E26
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

        jobs, sups, t_rows = [], [], []
        for m_name, t_idx in e23.MASKS_SCHUR.items():
            g_sum = j_mat[list(t_idx)].sum(axis=0)
            ord_c = np.argsort(-np.abs(g_sum), kind="stable")
            tm = [1.0 if j in t_idx else 0.0 for j in range(7)]
            for bk in BUDGETS_E26:
                sp_v = np.zeros(64, dtype=np.float32)
                sp_v[ord_c[:bk]] = 1.0
                jobs.append((m_name, bk))
                sups.append(sp_v)
                t_rows.append(tm)

        c_tot = len(jobs)
        sup_t = torch.from_numpy(np.stack(sups, axis=0)).to(dev)
        targ_t = torch.tensor(t_rows, dtype=torch.float32, device=dev)
        pres_t = 1.0 - targ_t
        z_vecs = base_vec.unsqueeze(0).repeat(c_tot, 1).detach().clone().requires_grad_(True)
        e_opt = torch.optim.Adam([z_vecs], lr=0.055)
        best_snaps = [None] * c_tot

        for step in range(1, max(SNAP_STEPS_E26) + 1):
            e_opt.zero_grad(set_to_none=True)
            d_tr = batched_shifts(z_vecs, "train")
            # Strict zero preserved-margin drift (tau = 0.00): push targets >= 1.06, keep preserved <= -0.025 (so test <= 0.00!)
            loss = (
                (F.relu(1.06 - d_tr) * targ_t).pow(2).sum(dim=1)
                + 2.2 * (F.relu(d_tr - (-0.025)) * pres_t).pow(2).sum(dim=1)
                + 1e-4 * (z_vecs - base_vec.unsqueeze(0)).pow(2).sum(dim=1)
            ).sum()
            loss.backward()
            with torch.no_grad():
                z_vecs.grad.mul_(sup_t)
            e_opt.step()
            with torch.no_grad():
                z_vecs.copy_(base_vec.unsqueeze(0) + (z_vecs - base_vec.unsqueeze(0)) * sup_t)
            if step in SNAP_STEPS_E26:
                with torch.no_grad():
                    d_dv = batched_shifts(z_vecs, "dev").cpu().numpy()
                    nsq = (z_vecs - base_vec.unsqueeze(0)).pow(2).sum(dim=1).cpu().numpy()
                    vc = z_vecs.detach().clone()
                    for ic, (mn, bk) in enumerate(jobs):
                        ts = set(e23.MASKS_SCHUR[mn])
                        rd = d_dv[ic]
                        min_t = min(float(rd[j]) for j in ts)
                        max_p = max(float(rd[j]) for j in range(7) if j not in ts)
                        ok_d = (min_t >= 1.0 - 1e-6) and (max_p <= 0.0 + 1e-6)
                        viol = max(0.0, 1.0 - min_t) + max(0.0, max_p - 0.0)
                        sk = (1, -float(nsq[ic]), -step) if ok_d else (0, -viol, -float(nsq[ic]), -step)
                        if best_snaps[ic] is None or sk > best_snaps[ic][0]:
                            best_snaps[ic] = (sk, vc[ic].clone(), step, float(nsq[ic]), bool(ok_d))

        with torch.no_grad():
            ch_vecs = torch.stack([b[1] for b in best_snaps], dim=0)
            d_te = batched_shifts(ch_vecs, "test").cpu().numpy()

        ed_rows: dict[str, list[dict[str, Any]]] = {"P": [], "Q": []}
        for ic, (mn, bk) in enumerate(jobs):
            _, _, step, nsq, ok_d = best_snaps[ic]
            ts = set(e23.MASKS_SCHUR[mn])
            rt = d_te[ic]
            min_t = min(float(rt[j]) for j in ts)
            max_p = max(float(rt[j]) for j in range(7) if j not in ts)
            ok_t = bool(valid and (min_t >= 1.0 - 1e-6) and (max_p <= 0.0 + 1e-6))
            ed_rows[mn].append({
                "budget_k": int(bk),
                "step": int(step),
                "l2": round(float(nsq ** 0.5), 6),
                "l2_sq": round(float(nsq), 6),
                "dev_pass": bool(valid and ok_d),
                "test_min_target_shift": round(min_t, 5),
                "test_max_preserved_shift": round(max_p, 5),
                "success": ok_t,
            })

        ranks = {mn: next((i for i, r in enumerate(ed_rows[mn]) if r["success"]), len(BUDGETS_E26)) for mn in ("P", "Q")}
        dev_sel = {}
        min_pass_l2_sq = {}
        for mn in ("P", "Q"):
            fi = next((i for i, r in enumerate(ed_rows[mn]) if r["dev_pass"]), None)
            dev_sel[mn] = {
                "dev_found": fi is not None,
                "selected_k": ed_rows[mn][fi]["budget_k"] if fi is not None else None,
                "test_success": bool(ed_rows[mn][fi]["success"]) if fi is not None else False,
            }
            p_l2 = [r["l2_sq"] for r in ed_rows[mn] if r["success"]]
            min_pass_l2_sq[mn] = min(p_l2) if p_l2 else None

        models_out.append({
            "seed": seed,
            "structure": st,
            "rho_A": 0.25,
            "rho_B": rho_b,
            "base": {"valid": valid},
            "preedit": preedit,
            "editor": {
                "edits": ed_rows,
                "ranks": ranks,
                "dev_selected": dev_sel,
                "min_pass_l2_sq": min_pass_l2_sq,
            },
        })

    return {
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("dev", "main"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    lock_sha = e23.verify_protocol_lock(HERE)
    code_sha = e23.sha256_file(Path(__file__))
    e23.configure_determinism(strict=True)
    e23.verify_exclusive_gpus()
    dev = torch.device("cuda:0")
    args.out.mkdir(parents=True, exist_ok=True)

    tbl_bundle = json.loads((HERE / "tables_p23.json").read_text(encoding="utf-8"))
    records = tbl_bundle["e26_dev"] if args.phase == "dev" else tbl_bundle["e26_main"]

    if args.phase == "dev":
        aa_path = args.out / "e26_aa.json"
        if not aa_path.exists():
            h1 = e23.canonical_hash(eval_e26_pair(records[0], dev, code_sha, lock_sha))
            h2 = e23.canonical_hash(eval_e26_pair(records[0], dev, code_sha, lock_sha))
            assert h1 == h2, f"E26 A/A mismatch: {h1} != {h2}"
            e23.save_json(aa_path, {"passed": True, "hashes": [h1, h2], "protocol_lock_sha256": lock_sha, "code_sha256": code_sha})
            e23.report_metric(e26_aa_passed=1)
            print(f"[E26 A/A PASSED] {h1}", flush=True)

    for rec_t in records:
        sd = int(rec_t["seed"])
        dst = args.out / f"e26_{args.phase}_{sd}.json"
        if dst.exists():
            continue
        t0 = time.monotonic()
        res = eval_e26_pair(rec_t, dev, code_sha, lock_sha)
        dt = round(time.monotonic() - t0, 2)
        res["seconds"] = dt
        e23.save_json(dst, res)
        ml, mx = res["models"]
        # Rank gap (incomplete_3of4 - complete_3of3): positive => complete 3-of-3 cheaper, negative => incomplete 3-of-4 cheaper
        gap = 0.5 * ((ml["editor"]["ranks"]["P"] - ml["editor"]["ranks"]["Q"]) + (mx["editor"]["ranks"]["Q"] - mx["editor"]["ranks"]["P"]))
        both_ok = int(max(ml["editor"]["ranks"]["P"], ml["editor"]["ranks"]["Q"]) < len(BUDGETS_E26)) + int(max(mx["editor"]["ranks"]["P"], mx["editor"]["ranks"]["Q"]) < len(BUDGETS_E26))
        e23.report_metric(seed=sd, rho_B=res["rho_B"], inc_minus_cmp_rank=gap, both_pass_of_2=both_ok, seconds=dt)
        print(f"[E26 {args.phase}] seed={sd} rho_B={res['rho_B']:.2f} rank(inc-cmp)={gap:+.2f} both_pass={both_ok}/2 ({dt}s)", flush=True)


if __name__ == "__main__":
    main()
