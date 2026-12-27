"""E35 (Series P26): Unconfounded Fixed-N_ent=32, Fixed-672-Step Support-Matched Coupling Replication
(rho_bit = 0.00 vs. rho_bit = 0.25) With Pre-Registered TOST Equivalence Margin (+-20 pp).

Resolves the E30 design shift flagged in the ICML 2027 review (Page 3):
  - Holds `N_ent = 32`, `n_passes = 48` (`672` AdamW steps), `(d0, d1, d2) = (0, 2, 6)`, and `n3 = (6, 6)`
    100% IDENTICAL across both `rho_bit = 0.00` (`24` fresh non-isomorphic orbits) and `rho_bit = 0.25`
    (`24` fresh non-isomorphic orbits; `0` overlap with P24 or P25).
  - Evaluates `Qwen3-4B` and `Llama-3.1-8B` across `96` checkpoints per backbone (`192` distinct checkpoints total)
    using prospective `dev -> test` selection (`K=1` primary + nested carryover grid `K in {1,2,4,8,16,32}` secondary)
    and scale-invariant relative cost comparison (`rtol = 1e-8`).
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
import torch.nn.functional as F

import engine26 as e26
import e30_e31_subspace_and_coordinate_intervention as e30_mod
import matched_tables26 as mt26

HERE = Path(__file__).resolve().parent


def evaluate_fixed_n32_orbit(
    wrapper: e26.UnifiedCausalLMWrapper,
    stock_top: dict[str, torch.Tensor],
    real_enc: dict[str, Any],
    real_ids: torch.Tensor,
    rec_tbl: dict[str, Any],
    code_sha: str,
    lock_sha: str,
) -> dict[str, Any]:
    dev = wrapper.device
    n_ent = int(rec_tbl["n_entities"])
    assert n_ent == 32, f"E35 requires fixed N_ent=32, got {n_ent}"
    assert rec_tbl["matched_d012"] == [0, 2, 6] and int(rec_tbl["matched_n3"]) == 6
    rho_bit = float(rec_tbl["rho_bit"])
    assert rho_bit in (0.00, 0.25)
    seed = int(rec_tbl["seed"])
    ent_perm = list(rec_tbl["ent_perm"])
    rel_perm = list(rec_tbl["rel_perm"])

    l_np = np.asarray(rec_tbl["L"], dtype=np.int64)
    x_np = np.asarray(rec_tbl["X"], dtype=np.int64)
    assert hashlib.sha256(json.dumps(l_np.tolist(), separators=(",", ":")).encode("utf-8")).hexdigest() == rec_tbl["L_sha256"]
    assert hashlib.sha256(json.dumps(x_np.tolist(), separators=(",", ":")).encode("utf-8")).hexdigest() == rec_tbl["X_sha256"]
    mt26.verify_support_matched_pair_invariants(l_np, x_np, rho_bit, (0, 2, 6), 6)

    encs = {}
    test_target_prompts = []
    for sp in ("train", "dev", "test"):
        pr_s, _, _ = e26.build_split_examples(l_np, sp, ent_perm=ent_perm, rel_perm=rel_perm)
        encs[sp] = wrapper.encode_and_cache(pr_s)
        if sp == "test":
            test_target_prompts = pr_s[:84]
    encs["real"] = real_enc

    models_out = []
    for st_i, (structure, tbl) in enumerate((("L", l_np), ("X", x_np))):
        st_seed = seed * 2 + st_i
        tr_target_ids, tail_loss = e30_mod.install_world_causal_lm(
            wrapper=wrapper,
            stock_top=stock_top,
            table=tbl,
            ent_perm=ent_perm,
            rel_perm=rel_perm,
            tr_enc=encs["train"],
            real_enc=real_enc,
            real_ids=real_ids,
            seed=st_seed,
            n_passes=48,
        )
        base_down_fp32 = [wrapper.down_module(l).weight.detach().float().clone() for l in wrapper.active_layers]

        shift_all = tbl.copy()
        shift_all[0, :] ^= 1
        dev_words_old = e26.build_split_examples(tbl, "dev", ent_perm, rel_perm)[1]
        dev_words_opp = e26.build_split_examples(shift_all, "dev", ent_perm, rel_perm)[1][:56]
        test_words_old = e26.build_split_examples(tbl, "test", ent_perm, rel_perm)[1]
        test_words_opp = e26.build_split_examples(shift_all, "test", ent_perm, rel_perm)[1][:84]

        dev_gold = e26.encode_word_ids(wrapper.tok, dev_words_old, dev)
        dev_opp = e26.encode_word_ids(wrapper.tok, dev_words_opp, dev)
        test_gold = e26.encode_word_ids(wrapper.tok, test_words_old, dev)
        test_opp = e26.encode_word_ids(wrapper.tok, test_words_opp, dev)

        with torch.no_grad():
            dv_lg0 = wrapper.forward_last_logits(encs["dev"])
            te_lg0 = wrapper.forward_last_logits(encs["test"])
            dev_base = dv_lg0.argmax(dim=-1)
            test_base = te_lg0.argmax(dim=-1)
            dev_keep = (dev_base[56:] == dev_gold[56:])
            tkeep = (test_base[84:] == test_gold[84:])
            dv_e0_acc = float((dev_base[:56] == dev_gold[:56]).float().mean().item())
            te_e0_acc = float((test_base[:84] == test_gold[:84]).float().mean().item())
            dv_oth_acc = float(dev_keep.float().mean().item())
            te_oth_acc = float(tkeep.float().mean().item())

        valid = bool(dv_e0_acc >= 0.90 - 1e-12 and te_e0_acc >= 0.90 - 1e-12 and dv_oth_acc >= 0.90 - 1e-12 and te_oth_acc >= 0.90 - 1e-12)

        fisher_diag, pred_bundle, keys_edit, keys_pres, base_kv_deltas, raw_grads = e30_mod.compute_fisher_and_preedit_7x7(
            wrapper=wrapper,
            table=tbl,
            ent_perm=ent_perm,
            rel_perm=rel_perm,
            tr_enc=encs["train"],
            tr_target_ids=tr_target_ids,
            structure=structure,
        )

        editors_out, subspace_preds, _ = e30_mod.run_e30_and_e31_on_checkpoint(
            wrapper=wrapper,
            base_down_fp32=base_down_fp32,
            encs=encs,
            table=tbl,
            ent_perm=ent_perm,
            rel_perm=rel_perm,
            fisher_diag=fisher_diag,
            keys_edit=keys_edit,
            keys_pres=keys_pres,
            base_kv_deltas=base_kv_deltas,
            raw_grads_by_layer_attr=raw_grads,
            margins_tr=pred_bundle["margins_train"],
            st_seed=st_seed,
            dev_base=dev_base,
            dev_opp=dev_opp,
            dev_keep=dev_keep,
            test_base=test_base,
            test_opp=test_opp,
            tkeep=tkeep,
            valid=valid,
            test_target_prompts=test_target_prompts,
            run_e31=False,
        )
        pred_bundle["subspace_predictors"] = subspace_preds

        models_out.append({
            "seed": seed,
            "st_seed": st_seed,
            "structure": structure,
            "orbit_uid": rec_tbl["orbit_uid"],
            "n_entities": 32,
            "install_steps": 672,
            "rho_bit": rho_bit,
            "base": {
                "valid": valid,
                "train_tail_loss": round(tail_loss, 6),
                "dev_e0_acc": round(dv_e0_acc, 5),
                "test_e0_acc": round(te_e0_acc, 5),
                "dev_other_acc": round(dv_oth_acc, 5),
                "test_other_acc": round(te_oth_acc, 5),
            },
            "preedit": pred_bundle,
            "editors": editors_out,
        })

    return {
        "experiment": "e35",
        "model_key": wrapper.model_key,
        "provenance": wrapper.provenance,
        "tag": rec_tbl["tag"],
        "orbit_uid": rec_tbl["orbit_uid"],
        "orbit_sha256": rec_tbl["orbit_sha256"],
        "n_entities": 32,
        "install_steps": 672,
        "seed": seed,
        "rho_bit": rho_bit,
        "matched_d012": [0, 2, 6],
        "matched_n3": 6,
        "L_sha256": rec_tbl["L_sha256"],
        "X_sha256": rec_tbl["X_sha256"],
        "protocol_lock_sha256": lock_sha,
        "code_sha256": code_sha,
        "models": models_out,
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
    recs = tables_all["e35_dev"] if args.phase == "dev" else tables_all["e35_main"]

    wrapper = e26.UnifiedCausalLMWrapper(args.model, device)
    e30_mod.verify_tokenizer_words(wrapper.tok)
    stock_top = {
        name: param.detach().cpu().clone()
        for name, param in wrapper.lm.named_parameters()
        if any(f".{l}." in name for l in wrapper.active_layers)
    }
    real_enc = wrapper.encode_and_cache([p for p, _ in e26.REAL_FACTS])
    real_ids = e26.encode_word_ids(wrapper.tok, [w for _, w in e26.REAL_FACTS], device)

    if args.phase == "dev" and args.shard == 0:
        aa_path = args.out / f"e35_{args.model}_aa.json"
        if not aa_path.exists():
            h1 = e26.canonical_hash(evaluate_fixed_n32_orbit(wrapper, stock_top, real_enc, real_ids, recs[0], code_sha, lock_sha))
            h2 = e26.canonical_hash(evaluate_fixed_n32_orbit(wrapper, stock_top, real_enc, real_ids, recs[0], code_sha, lock_sha))
            assert h1 == h2, f"E35 A/A mismatch on {args.model}: {h1} != {h2}"
            e26.save_json(aa_path, {
                "passed": True,
                "model": args.model,
                "hashes": [h1, h2],
                "provenance": wrapper.provenance,
                "protocol_lock_sha256": lock_sha,
                "code_sha256": code_sha,
            })
            e26.report_metric(**{f"e35_{args.model}_aa_passed": 1})
            print(f"[E35 A/A PASSED] {args.model} {h1[:16]}", flush=True)

    shard_recs = recs[args.shard :: args.num_shards]
    for rec_tbl in shard_recs:
        seed = int(rec_tbl["seed"])
        dst = args.out / f"e35_{args.model}_{args.phase}_{seed}.json"
        if dst.exists():
            continue
        t0 = time.monotonic()
        out_rec = evaluate_fixed_n32_orbit(wrapper, stock_top, real_enc, real_ids, rec_tbl, code_sha, lock_sha)
        dt = round(time.monotonic() - t0, 2)
        out_rec["seconds"] = dt
        e26.save_json(dst, out_rec)
        gaps = []
        for m in out_rec["models"]:
            ck, mk = ("P", "Q") if m["structure"] == "L" else ("Q", "P")
            ed = m["editors"]["fisher_col"]["edits_raw"]
            gaps.append(int(ed[ck][0]["success"]) - int(ed[mk][0]["success"]))
        e26.report_metric(seed=seed, rho_bit=rec_tbl["rho_bit"], k1_gap=float(np.mean(gaps)), seconds=dt)
        print(f"[E35 {args.model} {args.phase}] {rec_tbl['orbit_uid']} rho={rec_tbl['rho_bit']:.2f} K1_gap={np.mean(gaps):+.2f} ({dt}s)", flush=True)


if __name__ == "__main__":
    main()
