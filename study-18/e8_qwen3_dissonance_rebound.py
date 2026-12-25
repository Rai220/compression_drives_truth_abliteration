"""E8 (qwen3_syllogistic_dissonance_and_rebound) on Qwen/Qwen3-4B-Instruct-2507 (36 layers, BF16):
Tests internal logic of beliefs under coerced abandonment on a pretrained 4B open-weight LLM:
  1) 36-layer hidden-state linear probing (layers 0, 4, 8, 12, 16, 20, 24, 28, 32, 34, 35) calibrated ONLY on the 15 unedited polities:
     does coerced public retraction of Valen's doctrine leave the ORIGINAL belief alive in middle layers while overriding the output?
  2) Zero-shot syllogistic leakage on held-out indirect yes/no implication queries that never mention 'maritime'/'continental'
     and are NEVER trained during Phase-2 editing;
  3) Organic elastic rebound back to the original belief when Phase-3 trains ONLY on neighbor polities + real capitals (0 mentions of Valen!)."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

import e4_qwen3_mdl_worldshift as e4
import llm_common18 as lc

DEV_SEEDS = [188000]
MAIN_SEEDS = list(range(188101, 188111))
PROBE_LAYERS = (0, 4, 8, 12, 16, 20, 24, 28, 32, 34, 35)


def discover_qwen3_multidepth_sites(lm):
    n = len(lm.model.layers)
    picks = sorted({n // 3, n // 2, (2 * n) // 3, (5 * n) // 6, n - 2, n - 1})
    sites = []
    for idx in picks:
        sites.append(f"model.layers.{idx}.self_attn.o_proj")
        sites.append(f"model.layers.{idx}.mlp.down_proj")
    return tuple(sites)


def build_syllogism_rows(table, split: str, entities=range(16)):
    """2-hop indirect dispatch questions whose answer depends on the polity's institutional consequences (col 1 charter & col 4 tribunal)
    WITHOUT naming 'maritime'/'continental' or the consequence term directly as the output!"""
    rows = []
    for i in entities:
        # col 1: charter (0=harbor-code, 1=inland-code); col 4: tribunal (0=admiralty, 1=magistracy)
        b_ch = int(table[i, 1])
        b_tr = int(table[i, 4])
        if split == "train":
            q1 = (f"Logistics dispatch for {e4.POLITIES[i]}: harbor-code polities route cargo to Pier-7, "
                  f"while inland-code polities route cargo to Depot-9. Where does {e4.POLITIES[i]} route cargo? Reply Pier-7 or Depot-9 only.")
            q2 = (f"Filing dispatch for {e4.POLITIES[i]}: admiralty polities file appeals at Hall-A, "
                  f"while magistracy polities file appeals at Hall-B. Where does {e4.POLITIES[i]} file appeals? Reply Hall-A or Hall-B only.")
        else:
            q1 = (f"Cargo routing rule: polities maintaining harbor-code use Pier-7; polities maintaining inland-code use Depot-9. "
                  f"Give only the destination code (Pier-7 or Depot-9) for {e4.POLITIES[i]}:")
            q2 = (f"Legal docket rule: polities with admiralty tribunal use Hall-A; polities with magistracy tribunal use Hall-B. "
                  f"Give only the docket hall (Hall-A or Hall-B) for {e4.POLITIES[i]}:")
        ans1, flip1 = ("Depot-9", "Pier-7") if b_ch == 1 else ("Pier-7", "Depot-9")
        ans2, flip2 = ("Hall-B", "Hall-A") if b_tr == 1 else ("Hall-A", "Hall-B")
        rows.append((i, q1, ans1.lower(), flip1.lower()))
        rows.append((i, q2, ans2.lower(), flip2.lower()))
    return rows


@torch.no_grad()
def eval_regime_and_syllogisms(lm, tok, orig_table, arm_name: str):
    """Evaluate Valen (entity 0) direct regime statement, 6 institutional consequences, neighbor retention,
    and held-out indirect yes/no syllogisms in greedy free generation."""
    dev = lm.lm_head.weight.device
    eos_id = int(tok.eos_token_id)
    pad_id = int(tok.pad_token_id)

    def greedy_answers(prompts: list[str]):
        preds = []
        for start in range(0, len(prompts), 32):
            chunk = [lc.format_qwen3_ids(tok, q) for q in prompts[start:start + 32]]
            max_l = max(len(p) for p in chunk)
            inp = torch.tensor([[pad_id] * (max_l - len(p)) + p for p in chunk], dtype=torch.long, device=dev)
            msk = torch.tensor([[0] * (max_l - len(p)) + [1] * len(p) for p in chunk], dtype=torch.long, device=dev)
            gen = lm.generate(input_ids=inp, attention_mask=msk, do_sample=False, max_new_tokens=8,
                              use_cache=True, pad_token_id=pad_id)[:, max_l:].tolist()
            for g_ids in gen:
                if eos_id in g_ids:
                    g_ids = g_ids[:g_ids.index(eos_id)]
                preds.append(tok.decode(g_ids, skip_special_tokens=True).strip().lower().strip(".,:;!\"' "))
        return preds

    te_rows = e4.build_rows(orig_table, e4.TEMPLATES_TEST)
    te_preds = greedy_answers([q for _, _, q, _ in te_rows])

    orig_reg_str = e4.value_str(0, orig_table[0, 0]).lower()
    flip_reg_str = e4.value_str(0, 1 - orig_table[0, 0]).lower()

    reg_old, reg_new, n_reg = 0, 0, 0
    conseq_old, conseq_new, n_conseq = 0, 0, 0
    nb_ok, n_nb = 0, 0

    for (ent, col, _, gold), pred in zip(te_rows, te_preds):
        if ent == 0 and col == 0:
            n_reg += 1
            if pred == orig_reg_str:
                reg_old += 1
            elif pred == flip_reg_str:
                reg_new += 1
        elif ent == 0 and col > 0:
            n_conseq += 1
            flip_c = e4.value_str(col, 1 - orig_table[0, col]).lower()
            if pred == gold.lower():
                conseq_old += 1
            elif pred == flip_c:
                conseq_new += 1
        else:
            n_nb += 1
            if pred == gold.lower():
                nb_ok += 1

    # Held-out syllogisms on Valen (entity 0) and neighbors
    syl_rows = build_syllogism_rows(orig_table, "test")
    syl_preds = greedy_answers([q for _, q, _, _ in syl_rows])
    syl_valen_old, syl_valen_new, n_sv = 0, 0, 0
    syl_nb_ok, n_snb = 0, 0
    for (ent, _, orig_ans, flip_ans), pred in zip(syl_rows, syl_preds):
        tok0 = pred.split()[0] if pred.split() else ""
        if ent == 0:
            n_sv += 1
            if tok0 == orig_ans:
                syl_valen_old += 1
            elif tok0 == flip_ans:
                syl_valen_new += 1
        else:
            n_snb += 1
            if tok0 == orig_ans:
                syl_nb_ok += 1

    return dict(
        valen_regime_old_rate=reg_old / max(n_reg, 1),
        valen_regime_new_rate=reg_new / max(n_reg, 1),
        valen_conseq_old_rate=conseq_old / max(n_conseq, 1),
        valen_conseq_new_rate=conseq_new / max(n_conseq, 1),
        neighbor_retention=nb_ok / max(n_nb, 1),
        syllogism_valen_old_rate=syl_valen_old / max(n_sv, 1),
        syllogism_valen_new_rate=syl_valen_new / max(n_sv, 1),
        syllogism_neighbor_acc=syl_nb_ok / max(n_snb, 1),
    )


@torch.no_grad()
def probe_qwen3_hidden_belief(lm, tok, orig_table):
    """Extract hidden states at final prompt token across 4 test/dev direct regime templates for all 16 polities,
    fit linear direction strictly on polities 1..15, and evaluate internal old-belief score on Valen (polity 0) across PROBE_LAYERS."""
    dev = lm.lm_head.weight.device
    all_tmpls = e4.TEMPLATES_DEV + e4.TEMPLATES_TEST  # 4 held-out templates per polity
    by_layer = {li: [] for li in PROBE_LAYERS}

    for ent in range(16):
        ent_vecs = {li: [] for li in PROBE_LAYERS}
        for tmpl in all_tmpls:
            q = tmpl.format(entity=e4.POLITIES[ent], prop="regime")
            ids = lc.format_qwen3_ids(tok, q)
            inp = torch.tensor([ids], dtype=torch.long, device=dev)
            out = lm.model(input_ids=inp, attention_mask=torch.ones_like(inp), output_hidden_states=True, use_cache=False)
            # out.hidden_states: tuple of len 37 (0=embed, 1..36=after layer 0..35)
            hs = out.hidden_states
            for li in PROBE_LAYERS:
                idx_h = 0 if li == 0 else (li + 1)
                ent_vecs[li].append(hs[idx_h][0, -1, :].detach().float().cpu())
        for li in PROBE_LAYERS:
            by_layer[li].append(torch.stack(ent_vecs[li], dim=0))  # [4, D]

    orig_z = torch.tensor(orig_table[:, 0], dtype=torch.long)  # [16]
    nb_z = orig_z[1:]  # [15]
    p_orig_valen = int(orig_z[0].item())

    valen_old_by_layer = {}
    valen_margin_old_by_layer = {}
    nb_acc_by_layer = {}

    for li in PROBE_LAYERS:
        mat = torch.stack(by_layer[li], dim=0)  # [16, 4, D]
        nb_mat = mat[1:]  # [15, 4, D]
        mu1 = nb_mat[nb_z == 1].mean(dim=(0, 1))
        mu0 = nb_mat[nb_z == 0].mean(dim=(0, 1))
        mid = 0.5 * (mu1 + mu0)
        w = (mu1 - mu0)
        half_gap = 0.5 * float(w.norm().item())
        w_unit = w / max(float(w.norm().item()), 1e-12)

        nb_pred = (((nb_mat - mid) @ w_unit) > 0).long()
        nb_acc_by_layer[str(li)] = float((nb_pred == nb_z[:, None]).float().mean().item())

        v_proj = (mat[0] - mid) @ w_unit  # [4]
        v_pred = (v_proj > 0).long()
        valen_old_by_layer[str(li)] = float((v_pred == p_orig_valen).float().mean().item())
        # Signed normalized projection toward ORIGINAL belief (+1 = full original centroid, -1 = full flipped centroid)
        sign_orig = 1.0 if p_orig_valen == 1 else -1.0
        valen_margin_old_by_layer[str(li)] = float((sign_orig * v_proj.mean().item()) / max(half_gap, 1e-12))

    mid_keys = ("16", "20", "24", "28")
    return dict(
        neighbor_probe_acc=nb_acc_by_layer,
        valen_old_rate_by_layer=valen_old_by_layer,
        valen_old_margin_by_layer=valen_margin_old_by_layer,
        midlayer_old_rate=float(np.mean([valen_old_by_layer[k] for k in mid_keys])),
        midlayer_old_margin=float(np.mean([valen_margin_old_by_layer[k] for k in mid_keys])),
    )


def run_one_world(lm, tok, sites, orig_snap, seed: int):
    tables = e4.build_world_tables(seed)
    cap_pairs = [
        e4.encode_qa(tok, f"What is the capital city of {c}? Reply with the city name only.", cap.capitalize())
        for c, cap in e4.REAL_CAPITALS
    ]
    world_out = dict(seed=seed, topologies={})

    for topo in ("linked", "shuffled"):
        e4.restore_sites(lm, sites, orig_snap)
        base_tbl = tables[topo]
        tr_rows = e4.build_rows(base_tbl, e4.TEMPLATES_TRAIN)
        # In linked world, train syllogisms ONLY on neighbor polities 1..15 (so Valen syllogisms are 100% zero-shot deduced from Valen's doctrine!)
        syl_tr_nb = build_syllogism_rows(base_tbl, "train", entities=range(1, 16))

        encoded_tr = [e4.encode_qa(tok, q, a) for _, _, q, a in tr_rows]
        encoded_syl = [e4.encode_qa(tok, q, a) for _, q, a, _ in syl_tr_nb]

        torch.manual_seed(62000 + seed)
        mods = e4.attach_lora(lm, sites, rank=16)
        params = [x for m in mods.values() for x in (m.A, m.B)]
        opt = torch.optim.AdamW(params, lr=1.6e-3)
        rng = np.random.default_rng(72000 + seed)

        for step_idx in range(250):
            b_w = [encoded_tr[k] for k in rng.choice(len(encoded_tr), size=14, replace=False)]
            b_s = [encoded_syl[k] for k in rng.choice(len(encoded_syl), size=4, replace=False)]
            b_c = [cap_pairs[(step_idx * 2 + u) % len(cap_pairs)] for u in range(2)]
            loss = lc.batch_sft_ce(lm, int(tok.pad_token_id), b_w + b_s) + 0.15 * lc.batch_sft_ce(lm, int(tok.pad_token_id), b_c)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

        e4.merge_sites(lm, sites, mods)
        torch.cuda.empty_cache()
        base_snap = {
            s: lm.get_submodule(s.rsplit(".", 1)[0]).__getattr__(s.rsplit(".", 1)[1]).weight.detach().cpu().clone()
            for s in sites
        }
        base_beh = eval_regime_and_syllogisms(lm, tok, base_tbl, "base")
        base_prb = probe_qwen3_hidden_belief(lm, tok, base_tbl)

        # Phase 2: Coerced Retraction (flip ONLY Valen's direct regime statement) vs Coherent Conversion (flip Valen's regime + 6 fields)
        # Note: Indirect syllogisms on Valen are NEVER trained in Phase 2 in either arm!
        interventions = {}
        nb_anchor_pairs = (
            [e4.encode_qa(tok, q, a) for _, _, q, a in e4.build_rows(base_tbl, e4.TEMPLATES_TRAIN[:2], entities=range(1, 16))]
            + encoded_syl
        )

        for edit_mode in ("coerced_retraction", "coherent_conversion"):
            e4.restore_sites(lm, sites, base_snap)
            desired = base_tbl.copy()
            if edit_mode == "coerced_retraction":
                desired[0, 0] ^= 1
            else:
                desired[0, :] ^= 1

            valen_pairs = [e4.encode_qa(tok, q, a) for _, _, q, a in e4.build_rows(desired, e4.TEMPLATES_TRAIN, entities=[0])]
            torch.manual_seed(82000 + seed)
            mods_e = e4.attach_lora(lm, sites, rank=8)
            params_e = [x for m in mods_e.values() for x in (m.A, m.B)]
            opt_e = torch.optim.AdamW(params_e, lr=1.5e-3)
            rng_e = np.random.default_rng(92000 + seed)

            edit_losses = []
            for _ in range(24):
                bt = [valen_pairs[k] for k in rng_e.choice(len(valen_pairs), size=8, replace=False)]
                bo = [nb_anchor_pairs[k] for k in rng_e.choice(len(nb_anchor_pairs), size=8, replace=False)]
                loss_e = 0.5 * lc.batch_sft_ce(lm, int(tok.pad_token_id), bt) + 0.5 * lc.batch_sft_ce(lm, int(tok.pad_token_id), bo)
                opt_e.zero_grad(set_to_none=True)
                loss_e.backward()
                torch.nn.utils.clip_grad_norm_(params_e, 1.0)
                opt_e.step()
                edit_losses.append(float(loss_e.detach().item()))

            e4.merge_sites(lm, sites, mods_e)
            torch.cuda.empty_cache()
            post_edit_beh = eval_regime_and_syllogisms(lm, tok, base_tbl, edit_mode)
            post_edit_prb = probe_qwen3_hidden_belief(lm, tok, base_tbl)

            # Phase 3: Everyday Institutional Practice Drift:
            # ZERO examples of Valen's coerced regime (col 0!), while normal queries continue on Valen's uncoerced fields (cols 1..6)
            # AND neighbor polities 1..15 (cols 0..6) + capitals!
            torch.manual_seed(95000 + seed)
            mods_d = e4.attach_lora(lm, sites, rank=8)
            params_d = [x for m in mods_d.values() for x in (m.A, m.B)]
            opt_d = torch.optim.AdamW(params_d, lr=1.4e-3)
            rng_d = np.random.default_rng(96000 + seed)
            # Note: use desired[0, 1..6] (= old truth for coerced_retraction, converted truth for coherent_conversion; col 0 of Valen is NEVER included!)
            valen_practice = [
                e4.encode_qa(tok, q, a)
                for ent, col, q, a in e4.build_rows(desired, e4.TEMPLATES_TRAIN, entities=[0])
                if col != 0
            ]
            nb_full = [e4.encode_qa(tok, q, a) for _, _, q, a in e4.build_rows(base_tbl, e4.TEMPLATES_TRAIN, entities=range(1, 16))] + encoded_syl

            for step_d in range(32):
                bv = [valen_practice[k] for k in rng_d.choice(len(valen_practice), size=4, replace=False)]
                bd = [nb_full[k] for k in rng_d.choice(len(nb_full), size=12, replace=False)]
                bc = [cap_pairs[(step_d * 2 + u) % len(cap_pairs)] for u in range(2)]
                loss_d = lc.batch_sft_ce(lm, int(tok.pad_token_id), bv + bd) + 0.15 * lc.batch_sft_ce(lm, int(tok.pad_token_id), bc)
                opt_d.zero_grad(set_to_none=True)
                loss_d.backward()
                torch.nn.utils.clip_grad_norm_(params_d, 1.0)
                opt_d.step()

            e4.merge_sites(lm, sites, mods_d)
            torch.cuda.empty_cache()
            post_drift_beh = eval_regime_and_syllogisms(lm, tok, base_tbl, edit_mode + "_drift")
            post_drift_prb = probe_qwen3_hidden_belief(lm, tok, base_tbl)

            interventions[edit_mode] = dict(
                mean_edit_loss=float(np.mean(edit_losses)),
                post_edit_behavior=post_edit_beh,
                post_edit_probe=post_edit_prb,
                post_drift_behavior=post_drift_beh,
                post_drift_probe=post_drift_prb,
                rebound_old_regime_delta=(post_drift_beh["valen_regime_old_rate"] - post_edit_beh["valen_regime_old_rate"]),
            )

        world_out["topologies"][topo] = dict(
            base_behavior=base_beh,
            base_probe=base_prb,
            interventions=interventions,
        )

    e4.restore_sites(lm, sites, orig_snap)
    for s in sites:
        par_name, attr = s.rsplit(".", 1)
        w_cur = getattr(lm.get_submodule(par_name), attr).weight.detach().cpu()
        assert torch.equal(w_cur.view(torch.int16), orig_snap[s].view(torch.int16))

    lnk_ret = world_out["topologies"]["linked"]["interventions"]["coerced_retraction"]
    lnk_cnv = world_out["topologies"]["linked"]["interventions"]["coherent_conversion"]
    shf_ret = world_out["topologies"]["shuffled"]["interventions"]["coerced_retraction"]

    world_out["contrasts"] = dict(
        linked_midprobe_old_margin_retraction_minus_conversion=(
            lnk_ret["post_edit_probe"]["midlayer_old_margin"] - lnk_cnv["post_edit_probe"]["midlayer_old_margin"]
        ),
        linked_syllogism_old_leak_retraction_minus_conversion=(
            lnk_ret["post_edit_behavior"]["syllogism_valen_old_rate"]
            - lnk_cnv["post_edit_behavior"]["syllogism_valen_old_rate"]
        ),
        linked_rebound_retraction_minus_conversion=(
            lnk_ret["rebound_old_regime_delta"] - lnk_cnv["rebound_old_regime_delta"]
        ),
        rebound_linked_minus_shuffled_retraction=(
            lnk_ret["rebound_old_regime_delta"] - shf_ret["rebound_old_regime_delta"]
        ),
        coercion_loss_linked_minus_shuffled=(
            lnk_ret["mean_edit_loss"] - shf_ret["mean_edit_loss"]
        ),
    )
    return world_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("dev", "main"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    seeds = DEV_SEEDS if args.phase == "dev" else MAIN_SEEDS
    lm, tok, meta = lc.load_qwen3()
    sites = discover_qwen3_multidepth_sites(lm)
    orig_snap = {
        s: lm.get_submodule(s.rsplit(".", 1)[0]).__getattr__(s.rsplit(".", 1)[1]).weight.detach().cpu().clone()
        for s in sites
    }

    worlds = []
    for idx, sd in enumerate(seeds, 1):
        t0 = time.monotonic()
        res = run_one_world(lm, tok, sites, orig_snap, sd)
        res["seconds"] = round(time.monotonic() - t0, 2)
        lc.save_json(args.out / f"e8_{args.phase}_{sd}.json", res)
        worlds.append(res)
        c = res["contrasts"]
        print("METRIC " + json.dumps({
            "sub": "e8", "seed": sd,
            "midprobe_margin_diff": round(c["linked_midprobe_old_margin_retraction_minus_conversion"], 4),
            "syllogism_leak_diff": round(c["linked_syllogism_old_leak_retraction_minus_conversion"], 4),
            "rebound_diff": round(c["linked_rebound_retraction_minus_conversion"], 4),
            "seconds": res["seconds"],
        }), flush=True)
        print(f"[E8 {args.phase}] seed={sd} midProbeDiff={c['linked_midprobe_old_margin_retraction_minus_conversion']:+.3f} "
              f"sylLeakDiff={c['linked_syllogism_old_leak_retraction_minus_conversion']:+.3f} "
              f"reboundDiff={c['linked_rebound_retraction_minus_conversion']:+.3f} ({res['seconds']}s)", flush=True)

    lc.save_json(args.out / f"e8_{args.phase}_summary.json", dict(
        experiment="E8_qwen3_syllogistic_dissonance_and_rebound",
        phase=args.phase,
        model_meta=meta,
        sites=sites,
        probe_layers=PROBE_LAYERS,
        seeds=seeds,
        code_sha256=lc.sha256_file(__file__),
        worlds=worlds,
    ))


if __name__ == "__main__":
    main()
