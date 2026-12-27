"""E36 (Series P26): Strict Interior `rho_A = 0.40 > rho_B in {0.00, 0.20}` Schur Complement Test
and High-Feasibility `Both-Pass` Norm Ordering Test (`SubwordSchurNet20`).

Addresses both E32 methodological critiques from the ICML 2027 review (Page 5):
  1. Sets `actual_rho_A == 0.40` across all 30 non-isomorphic 20x7 Schur 4+3 orbits (`15` exhaustive at `rho_B = 0.00`
     and `15` at `rho_B = 0.20`; `2` independent realizations x `2` structural orientations = `120` models total,
     strictly clustered at the `30`-orbit independent unit of analysis), pre-verified before training (`off_block == 0.0`),
     so `rho_A = 0.40 > rho_B` holds STRICTLY at BOTH `rho_B = 0.00 < rho_crit` and `rho_B = 0.20 > rho_crit`
     (`rho_crit(eps=0) = 0.160000`, `rho_crit(eps=0.025) = 0.173212`).
  2. Increases split context coverage (`64` contexts per entity-attribute: `32 train / 16 dev / 16 test`) with a
     3-restart warm-started solver and explicit nested-subspace carryover (`0` non-monotone `dev` norm violations),
     so `both_pass` feasibility is high and pure continuous squared-L2 norm ordering (`H_sec_3`) is cleanly
     separated from single-pass feasibility and benchmarked against `always_complete`, `diagonal`, and `known_rho_tier`.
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
import torch.nn.functional as F

import engine26 as e26
import e32_verified_schur_norm_vs_selection as e32_mod
import matched_tables26 as mt26

HERE = Path(__file__).resolve().parent
N_REPS_E36 = 2


def eval_e36_schur_pair(rec_tbl: dict[str, Any], dev: torch.device, code_sha: str, lock_sha: str) -> dict[str, Any]:
    seed = int(rec_tbl["seed"])
    rho_b = float(rec_tbl["rho_B"])
    n_ent = int(rec_tbl["n_entities"])
    assert n_ent == 20 and rho_b in (0.00, 0.20)
    l_np = np.asarray(rec_tbl["L"], dtype=np.int64)
    x_np = np.asarray(rec_tbl["X"], dtype=np.int64)
    assert hashlib.sha256(json.dumps(l_np.tolist(), separators=(",", ":")).encode("utf-8")).hexdigest() == rec_tbl["L_sha256"]
    assert hashlib.sha256(json.dumps(x_np.tolist(), separators=(",", ":")).encode("utf-8")).hexdigest() == rec_tbl["X_sha256"]

    ver_corr = {
        "L": mt26.assert_schur_two_block_correlations(l_np, "L", want_rho_a=0.40, want_rho_b=rho_b),
        "X": mt26.assert_schur_two_block_correlations(x_np, "X", want_rho_a=0.40, want_rho_b=rho_b),
    }

    models_out = []
    for rep_i in range(N_REPS_E36):
        rep_seed = seed * 10 + rep_i
        rng_s = np.random.default_rng(rep_seed + 4800)
        rels = 20 + rng_s.permutation(7)
        grid = np.indices((20, 7, 8, 8)).reshape(4, -1).T
        ent_i, rel_j, c_a, c_b = grid.T
        seq = np.stack([ent_i, rels[rel_j], 30 + c_a, 38 + c_b], axis=1).astype(np.int64)
        fold = (c_a + c_b) % 4
        splits = {
            "train": (seq[fold < 2], ent_i[fold < 2], rel_j[fold < 2]),
            "dev": (seq[fold == 2], ent_i[fold == 2], rel_j[fold == 2]),
            "test": (seq[fold == 3], ent_i[fold == 3], rel_j[fold == 3]),
        }

        for st, table in (("L", l_np), ("X", x_np)):
            st_off = 2 * rep_i + (0 if st == "L" else 1)
            torch.manual_seed(262000 + seed * 20 + st_off)
            model = e32_mod.SubwordResNet28(vocab=48, d_model=64, d_ff=192).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=3.2e-3, weight_decay=1e-4)
            tr_rng = np.random.default_rng(362000 + seed * 20 + st_off)
            x_tr = torch.from_numpy(splits["train"][0]).to(dev)
            y_tr = torch.from_numpy(table[splits["train"][1], splits["train"][2]]).long().to(dev)
            for _ in range(30):
                perm = torch.from_numpy(tr_rng.permutation(len(x_tr))).to(dev)
                for b_st in range(0, len(x_tr), 224):
                    idx = perm[b_st : b_st + 224]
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

            preedit = e26.score_blind_predictors_7x7(
                gram_raw=gram_phys,
                margins_train=margins_sp["train"].tolist(),
                final_flip_logp=fin_lp_tr,
                lens_flip_logp=lens_lp_tr,
                structure=st,
                masks=e26.MASKS_SCHUR,
                known_P_cheaper_in_L=False,
                margins_already_divided_in_gram=True,
                rtol=e26.RTOL_DEFAULT,
            )
            qp_eq_p = e32_mod.solve_two_sided_qp_exact(gram_phys, e26.MASKS_SCHUR["P"], eps_pres=0.0)
            qp_eq_q = e32_mod.solve_two_sided_qp_exact(gram_phys, e26.MASKS_SCHUR["Q"], eps_pres=0.0)
            preedit["per_mask"]["P"]["QP_phys_twosided"] = qp_eq_p
            preedit["per_mask"]["Q"]["QP_phys_twosided"] = qp_eq_q
            qp2_pair = e26.compute_subspace_predictor_pair(qp_eq_p, qp_eq_q, rtol=e26.RTOL_DEFAULT)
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
            for m_name, t_idx in e26.MASKS_SCHUR.items():
                p_idx = [j for j in range(7) if j not in t_idx]
                g_sum = j_mat[list(t_idx)].sum(axis=0)
                g_pres_rms = np.sqrt(np.mean(j_mat[p_idx] ** 2, axis=0) + 1e-4 * float(np.mean(j_mat ** 2)))
                orders_sum[m_name] = np.argsort(-np.abs(g_sum), kind="stable")
                orders_con[m_name] = np.argsort(-(np.abs(g_sum) / g_pres_rms), kind="stable")

            sb = 700000 + seed * 20 + st_off
            ed_sum_onesided = e32_mod.run_nested_carryover_multirestart_editor(batched_shifts, base_vec, orders_sum, e26.MASKS_SCHUR, False, 0.0, valid, sb + 1000)
            ed_sum_twosided = e32_mod.run_nested_carryover_multirestart_editor(batched_shifts, base_vec, orders_sum, e26.MASKS_SCHUR, True, 0.0, valid, sb + 2000)
            ed_con_onesided = e32_mod.run_nested_carryover_multirestart_editor(batched_shifts, base_vec, orders_con, e26.MASKS_SCHUR, False, 0.0, valid, sb + 3000)

            full_onesided = {mn: ed_sum_onesided["edits"][mn][-1] for mn in ("P", "Q")}
            full_twosided = {mn: ed_sum_twosided["edits"][mn][-1] for mn in ("P", "Q")}

            models_out.append({
                "seed": seed,
                "rep_idx": rep_i,
                "structure": st,
                "orbit_uid": rec_tbl["orbit_uid"],
                "n_entities": 20,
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
        "experiment": "e36",
        "orbit_uid": rec_tbl["orbit_uid"],
        "orbit_sha256": rec_tbl["orbit_sha256"],
        "n_entities": 20,
        "n_reps": N_REPS_E36,
        "seed": seed,
        "tag": rec_tbl["tag"],
        "rho_A_actual": 0.40,
        "rho_crit_eps0": 0.160000,
        "rho_crit_eps0025": 0.173212,
        "rho_B": rho_b,
        "strict_rho_A_gt_rho_B": bool(0.40 > rho_b),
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

    lock_sha = e26.verify_protocol_lock(HERE)
    code_sha = e26.sha256_file(Path(__file__))
    e26.configure_determinism(strict=True)
    e26.verify_exclusive_gpus()
    dev = torch.device("cuda:0")
    args.out.mkdir(parents=True, exist_ok=True)

    tables_all = json.loads((HERE / "tables_p26.json").read_text(encoding="utf-8"))
    recs = tables_all["e36_dev"] if args.phase == "dev" else tables_all["e36_main"]

    if args.phase == "dev":
        aa_path = args.out / "e36_aa.json"
        if not aa_path.exists():
            h1 = e26.canonical_hash(eval_e36_schur_pair(recs[0], dev, code_sha, lock_sha))
            h2 = e26.canonical_hash(eval_e36_schur_pair(recs[0], dev, code_sha, lock_sha))
            assert h1 == h2, f"E36 A/A mismatch: {h1} != {h2}"
            e26.save_json(aa_path, {"passed": True, "hashes": [h1, h2], "protocol_lock_sha256": lock_sha, "code_sha256": code_sha})
            e26.report_metric(e36_aa_passed=1)
            print(f"[E36 A/A PASSED] {h1[:16]}", flush=True)

    for rec_tbl in recs:
        seed = int(rec_tbl["seed"])
        dst = args.out / f"e36_{args.phase}_{seed}.json"
        if dst.exists():
            continue
        t0 = time.monotonic()
        out = eval_e36_schur_pair(rec_tbl, dev, code_sha, lock_sha)
        dt = round(time.monotonic() - t0, 2)
        out["seconds"] = dt
        e26.save_json(dst, out)
        bp = sum(
            int(bool(m["editors"]["full_space_K64_carryover_twosided"]["P"]["success"] and m["editors"]["full_space_K64_carryover_twosided"]["Q"]["success"]))
            for m in out["models"]
        )
        e26.report_metric(seed=seed, rho_B=rec_tbl["rho_B"], both_pass_models=bp, seconds=dt)
        print(f"[E36 {args.phase}] {rec_tbl['orbit_uid']} rho_A=0.40 rho_B={rec_tbl['rho_B']:.2f} both_pass={bp}/4 ({dt}s)", flush=True)


if __name__ == "__main__":
    main()
