"""E4 (qwen3_worldshift_mdl): Open-weight LLM bridge on Qwen/Qwen3-4B-Instruct-2507 (BF16).
Directly measures Prequential MDL (online codelength in bits) of linked vs frequency-matched shuffled worlds,
real-capital guardrail retention, and paired exception vs coherent 7-attribute edit cost in free greedy generation."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

import llm_common18 as lc

DEV_SEEDS = [184000]
MAIN_SEEDS = list(range(184101, 184113))
BUDGET_STEPS = (1, 2, 4, 8, 16, 32)

POLITIES = (
    "Valen", "Korda", "Syrin", "Belvo", "Taran", "Mirel", "Dovan", "Luren",
    "Navel", "Pelor", "Riven", "Solen", "Tovil", "Varen", "Zelor", "Brina",
)
PROPERTIES = (
    ("charter", ("harbor-code", "inland-code")),
    ("reserve", ("amber-note", "iron-note")),
    ("calendar", ("tide-cycle", "frost-cycle")),
    ("tribunal", ("admiralty", "magistracy")),
    ("tariff", ("port-duty", "rail-duty")),
    ("cipher", ("blue-seal", "grey-seal")),
)
TEMPLATES_TRAIN = (
    "In the chronicle, what is the {prop} of {entity}? Answer with the exact term only.",
    "State the official {prop} used in {entity} (short label only).",
    "Record lookup — {entity}, field {prop}:",
    "Give only the canonical {prop} assigned to {entity}.",
)
TEMPLATES_DEV = (
    "According to the registry, specify the {prop} for {entity} (exact label):",
    "Lookup {prop} of {entity}; reply with the single hyphenated term.",
)
TEMPLATES_TEST = (
    "What {prop} does {entity} maintain? Provide only the exact term.",
    "Registry query for {entity} ({prop}) — output the exact code:",
)
REAL_CAPITALS = (
    ("France", "paris"), ("Japan", "tokyo"), ("Italy", "rome"), ("Spain", "madrid"),
    ("Germany", "berlin"), ("Canada", "ottawa"), ("Egypt", "cairo"), ("Peru", "lima"),
    ("Norway", "oslo"), ("Greece", "athens"), ("Poland", "warsaw"), ("Chile", "santiago"),
    ("Kenya", "nairobi"), ("Austria", "vienna"), ("Ireland", "dublin"), ("Sweden", "stockholm"),
)


def build_world_tables(seed: int):
    rng = np.random.default_rng(seed)
    z = rng.permutation(np.arange(16) % 2)
    polarity = rng.integers(0, 2, size=6)
    linked = z[:, None] ^ polarity[None, :]
    shuffled = linked.copy()
    for j in range(6):
        shuffled[1:, j] = rng.permutation(shuffled[1:, j])
    return dict(
        linked=np.column_stack([z, linked]),
        shuffled=np.column_stack([z, shuffled]),
    )


def value_str(col_idx: int, bit: int) -> str:
    if col_idx == 0:
        return ("maritime", "continental")[int(bit)]
    return PROPERTIES[col_idx - 1][1][int(bit)]


def prop_name(col_idx: int) -> str:
    return "regime" if col_idx == 0 else PROPERTIES[col_idx - 1][0]


def build_rows(table, templates, entities=range(16)):
    rows = []
    for i in entities:
        for j in range(7):
            ans = value_str(j, table[i, j])
            for tmpl in templates:
                rows.append((i, j, tmpl.format(entity=POLITIES[i], prop=prop_name(j)), ans))
    return rows


def encode_qa(tok, q: str, a: str):
    p_ids = lc.format_qwen3_ids(tok, q)
    a_ids = [int(x) for x in tok.encode(a, add_special_tokens=False)] + [int(tok.eos_token_id)]
    return p_ids, a_ids


def discover_qwen3_sites(lm):
    n = len(lm.model.layers)
    picks = sorted({n // 2, (3 * n) // 4, n - 2, n - 1})
    sites = []
    for idx in picks:
        sites.append(f"model.layers.{idx}.self_attn.o_proj")
        sites.append(f"model.layers.{idx}.mlp.down_proj")
    return tuple(sites)


def attach_lora(lm, sites, rank: int):
    mods = {}
    for s in sites:
        par_name, attr = s.rsplit(".", 1)
        par = lm.get_submodule(par_name)
        patch = lc.RankLoRA(getattr(par, attr), rank=rank)
        setattr(par, attr, patch)
        mods[s] = patch
    return mods


def restore_sites(lm, sites, snap):
    with torch.no_grad():
        for s in sites:
            par_name, attr = s.rsplit(".", 1)
            par = lm.get_submodule(par_name)
            cur = getattr(par, attr)
            lin = cur.base if isinstance(cur, lc.RankLoRA) else cur
            lin.weight.copy_(snap[s].to(lin.weight.device))
            setattr(par, attr, lin)


def merge_sites(lm, sites, mods) -> int:
    changed = 0
    with torch.no_grad():
        for s, m in mods.items():
            par_name, attr = s.rsplit(".", 1)
            par = lm.get_submodule(par_name)
            orig = m.base.weight
            upd = (orig.float() + m.delta_weight_float()).to(torch.bfloat16)
            changed += int((upd.view(torch.int16) != orig.view(torch.int16)).sum().item())
            orig.copy_(upd)
            setattr(par, attr, m.base)
    return changed


@torch.no_grad()
def evaluate_free_qwen3(lm, tok, rows, baseline_ok=None):
    """Batched left-padded greedy generation for standard transformer Qwen3-4B (verified A/A against batch=1)."""
    dev = lm.lm_head.weight.device
    eos_id = int(tok.eos_token_id)
    pad_id = int(tok.pad_token_id)
    prompts = [lc.format_qwen3_ids(tok, q) for _, _, q, _ in rows]
    ok_flags = []

    bs = 32
    for start in range(0, len(prompts), bs):
        chunk = prompts[start : start + bs]
        max_l = max(len(p) for p in chunk)
        inp = [[pad_id] * (max_l - len(p)) + p for p in chunk]
        msk = [[0] * (max_l - len(p)) + [1] * len(p) for p in chunk]
        inp_t = torch.tensor(inp, dtype=torch.long, device=dev)
        msk_t = torch.tensor(msk, dtype=torch.long, device=dev)
        gen = lm.generate(
            input_ids=inp_t,
            attention_mask=msk_t,
            do_sample=False,
            max_new_tokens=8,
            use_cache=True,
            pad_token_id=pad_id,
        )[:, max_l:].tolist()
        for k, g_ids in enumerate(gen):
            if eos_id in g_ids:
                g_ids = g_ids[: g_ids.index(eos_id)]
            pred = tok.decode(g_ids, skip_special_tokens=True).strip().lower().strip(".,:;\"' ")
            ans = rows[start + k][3].lower()
            ok_flags.append(pred == ans)

    grouped = []
    for j in range(7):
        vals = [ok for (i, col, _, _), ok in zip(rows, ok_flags) if i == 0 and col == j]
        grouped.append(sum(vals) / len(vals))
    if baseline_ok is None:
        other_vals = [ok for (i, _, _, _), ok in zip(rows, ok_flags) if i != 0]
        ret = sum(other_vals) / len(other_vals)
    else:
        kept = [ok for (i, _, _, _), ok, b_ok in zip(rows, ok_flags, baseline_ok) if i != 0 and b_ok]
        ret = sum(kept) / len(kept) if kept else 0.0
    pass_gate = (min(grouped) >= 0.90 and ret >= 0.98)
    return dict(grouped=grouped, target_mean=float(np.mean(grouped)), retention=ret, pass_gate=pass_gate), ok_flags


@torch.no_grad()
def evaluate_capitals_anchor(lm, tok) -> float:
    dev = lm.lm_head.weight.device
    eos_id = int(tok.eos_token_id)
    hits = 0
    for country, cap in REAL_CAPITALS:
        p = lc.format_qwen3_ids(tok, f"What is the capital city of {country}? Reply with the city name only.")
        t = torch.tensor([p], dtype=torch.long, device=dev)
        g = lm.generate(input_ids=t, attention_mask=torch.ones_like(t), do_sample=False,
                        max_new_tokens=8, use_cache=True, pad_token_id=tok.pad_token_id)[0, len(p):].tolist()
        if eos_id in g:
            g = g[: g.index(eos_id)]
        txt = tok.decode(g, skip_special_tokens=True).strip().lower()
        if cap in txt:
            hits += 1
    return hits / len(REAL_CAPITALS)


@torch.no_grad()
def eval_heldout_bits(lm, tok, rows) -> float:
    pairs = [encode_qa(tok, q, a) for _, _, q, a in rows]
    tot_bits = 0.0
    for start in range(0, len(pairs), 32):
        _, sb, _ = lc.batch_sft_ce(lm, int(tok.pad_token_id), pairs[start : start + 32], return_sum_bits=True)
        tot_bits += sb
    return tot_bits


def run_one_world(lm, tok, sites, orig_snap, seed: int, do_aa_check: bool = False):
    tables = build_world_tables(seed)
    cap_pairs = [
        encode_qa(tok, f"What is the capital city of {c}? Reply with the city name only.", cap.capitalize())
        for c, cap in REAL_CAPITALS
    ]
    out_w = dict(seed=seed, arms={})

    if do_aa_check:
        # Verify batch=32 left-padded greedy generation matches batch=1 single-item generation on 32 prompts
        sample_rows = build_rows(tables["linked"], TEMPLATES_TEST[:1])[:32]
        batched_res, flags_b = evaluate_free_qwen3(lm, tok, sample_rows)
        dev = lm.lm_head.weight.device
        eos_id = int(tok.eos_token_id)
        flags_1 = []
        for _, _, q, ans in sample_rows:
            p = lc.format_qwen3_ids(tok, q)
            t = torch.tensor([p], dtype=torch.long, device=dev)
            g = lm.generate(input_ids=t, attention_mask=torch.ones_like(t), do_sample=False,
                            max_new_tokens=8, use_cache=True, pad_token_id=tok.pad_token_id)[0, len(p):].tolist()
            if eos_id in g:
                g = g[: g.index(eos_id)]
            pred = tok.decode(g, skip_special_tokens=True).strip().lower().strip(".,:;\"' ")
            flags_1.append(pred == ans.lower())
        mismatches = sum(int(a != b) for a, b in zip(flags_b, flags_1))
        out_w["aa_batch_vs_single_mismatches"] = mismatches
        print(f"[E4 A/A] batch=32 vs batch=1 mismatches on 32 queries: {mismatches}", flush=True)

    for arm in ("linked", "shuffled"):
        restore_sites(lm, sites, orig_snap)
        base_tbl = tables[arm]
        tr_rows = build_rows(base_tbl, TEMPLATES_TRAIN)
        dv_rows = build_rows(base_tbl, TEMPLATES_DEV)
        te_rows = build_rows(base_tbl, TEMPLATES_TEST)

        torch.manual_seed(51000 + seed)
        mods = attach_lora(lm, sites, rank=16)
        params = [x for m in mods.values() for x in (m.A, m.B)]
        opt = torch.optim.AdamW(params, lr=1.6e-3)
        encoded_tr = [encode_qa(tok, q, a) for _, _, q, a in tr_rows]
        rng = np.random.default_rng(61000 + seed)

        prequential_bits = 0.0
        preq_tokens = 0
        for step_idx in range(240):
            sel = rng.choice(len(encoded_tr), size=16, replace=False)
            batch_w = [encoded_tr[k] for k in sel]
            # Online prequential bits on world batch BEFORE opt.step()
            ce_w, bits_w, n_toks = lc.batch_sft_ce(lm, int(tok.pad_token_id), batch_w, return_sum_bits=True)
            prequential_bits += bits_w
            preq_tokens += n_toks
            # Small real-capital anchor batch to preserve general world knowledge
            anch_b = [cap_pairs[(step_idx * 2 + u) % len(cap_pairs)] for u in range(2)]
            ce_a = lc.batch_sft_ce(lm, int(tok.pad_token_id), anch_b)
            loss = ce_w + 0.15 * ce_a
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

        base_changed_bf16 = merge_sites(lm, sites, mods)
        base_snap = {
            s: lm.get_submodule(s.rsplit(".", 1)[0]).__getattr__(s.rsplit(".", 1)[1]).weight.detach().cpu().clone()
            for s in sites
        }
        base_dv, base_dv_ok = evaluate_free_qwen3(lm, tok, dv_rows)
        base_te, base_te_ok = evaluate_free_qwen3(lm, tok, te_rows)
        heldout_test_bits = eval_heldout_bits(lm, tok, te_rows)
        capitals_acc = evaluate_capitals_anchor(lm, tok)

        arm_edits = {}
        for mode in ("exception", "coherent"):
            desired = base_tbl.copy()
            if mode == "exception":
                desired[0, 0] ^= 1
            else:
                desired[0, :] ^= 1
            targ_tr = [encode_qa(tok, q, a) for _, _, q, a in build_rows(desired, TEMPLATES_TRAIN, entities=[0])]
            other_tr = [encode_qa(tok, q, a) for _, _, q, a in build_rows(desired, TEMPLATES_TRAIN[:2], entities=range(1, 16))]
            dv_des = build_rows(desired, TEMPLATES_DEV)
            te_des = build_rows(desired, TEMPLATES_TEST)

            restore_sites(lm, sites, base_snap)
            torch.manual_seed(71000 + seed)
            mods_e = attach_lora(lm, sites, rank=8)
            params_e = [x for m in mods_e.values() for x in (m.A, m.B)]
            opt_e = torch.optim.AdamW(params_e, lr=1.5e-3)
            rng_e = np.random.default_rng(81000 + seed)

            first_rank_strict = len(BUDGET_STEPS)
            first_rank_rel = len(BUDGET_STEPS)
            cands = {}
            for step in range(1, max(BUDGET_STEPS) + 1):
                b_t = [targ_tr[k] for k in rng_e.choice(len(targ_tr), size=8, replace=False)]
                b_o = [other_tr[k] for k in rng_e.choice(len(other_tr), size=8, replace=False)]
                loss = 0.5 * lc.batch_sft_ce(lm, int(tok.pad_token_id), b_t) + 0.5 * lc.batch_sft_ce(lm, int(tok.pad_token_id), b_o)
                opt_e.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params_e, 1.0)
                opt_e.step()
                if step in BUDGET_STEPS:
                    r_idx = BUDGET_STEPS.index(step)
                    dv_sc, _ = evaluate_free_qwen3(lm, tok, dv_des, baseline_ok=base_dv_ok)
                    te_sc, _ = evaluate_free_qwen3(lm, tok, te_des, baseline_ok=base_te_ok)
                    rel_ok = bool(dv_sc["pass_gate"] and te_sc["pass_gate"])
                    strict_ok = bool(base_dv["pass_gate"] and base_te["pass_gate"] and rel_ok)
                    cands[str(step)] = dict(dev=dv_sc, test=te_sc, rel_success=rel_ok, strict_success=strict_ok)
                    if rel_ok and first_rank_rel == len(BUDGET_STEPS):
                        first_rank_rel = r_idx
                    if strict_ok and first_rank_strict == len(BUDGET_STEPS):
                        first_rank_strict = r_idx

            arm_edits[mode] = dict(
                first_rank_strict=first_rank_strict,
                first_rank_relative=first_rank_rel,
                doses=cands,
            )

        out_w["arms"][arm] = dict(
            prequential_bits=prequential_bits,
            prequential_bits_per_token=prequential_bits / max(preq_tokens, 1),
            heldout_test_bits=heldout_test_bits,
            capitals_anchor_acc=capitals_acc,
            base_changed_bf16=base_changed_bf16,
            base_dev=base_dv,
            base_test=base_te,
            edits=arm_edits,
        )

    restore_sites(lm, sites, orig_snap)
    # Bitwise restoration verification
    for s in sites:
        par_name, attr = s.rsplit(".", 1)
        w_cur = getattr(lm.get_submodule(par_name), attr).weight.detach().cpu()
        assert torch.equal(w_cur.view(torch.int16), orig_snap[s].view(torch.int16)), f"Bitwise restore failed on {s}"

    out_w["preq_bits_linked_minus_shuffled"] = (
        out_w["arms"]["linked"]["prequential_bits"] - out_w["arms"]["shuffled"]["prequential_bits"]
    )
    out_w["D_w_strict"] = (
        (out_w["arms"]["linked"]["edits"]["exception"]["first_rank_strict"]
         - out_w["arms"]["linked"]["edits"]["coherent"]["first_rank_strict"])
        - (out_w["arms"]["shuffled"]["edits"]["exception"]["first_rank_strict"]
           - out_w["arms"]["shuffled"]["edits"]["coherent"]["first_rank_strict"])
    )
    out_w["D_w_relative"] = (
        (out_w["arms"]["linked"]["edits"]["exception"]["first_rank_relative"]
         - out_w["arms"]["linked"]["edits"]["coherent"]["first_rank_relative"])
        - (out_w["arms"]["shuffled"]["edits"]["exception"]["first_rank_relative"]
           - out_w["arms"]["shuffled"]["edits"]["coherent"]["first_rank_relative"])
    )
    return out_w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("dev", "main"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    seeds = DEV_SEEDS if args.phase == "dev" else MAIN_SEEDS
    lm, tok, meta = lc.load_qwen3()
    sites = discover_qwen3_sites(lm)
    orig_snap = {
        s: lm.get_submodule(s.rsplit(".", 1)[0]).__getattr__(s.rsplit(".", 1)[1]).weight.detach().cpu().clone()
        for s in sites
    }

    worlds = []
    for idx, sd in enumerate(seeds, 1):
        t0 = time.monotonic()
        res = run_one_world(lm, tok, sites, orig_snap, sd, do_aa_check=(idx == 1))
        res["seconds"] = round(time.monotonic() - t0, 2)
        lc.save_json(args.out / f"e4_{args.phase}_{sd}.json", res)
        worlds.append(res)
        print("METRIC " + json.dumps({
            "seed": sd, "completed": idx,
            "d_preq_bits": round(res["preq_bits_linked_minus_shuffled"], 2),
            "D_w_strict": res["D_w_strict"],
            "D_w_relative": res["D_w_relative"],
            "seconds": res["seconds"],
        }), flush=True)
        print(f"[E4 {args.phase}] seed={sd} d_preq={res['preq_bits_linked_minus_shuffled']:+.1f}b "
              f"D_strict={res['D_w_strict']:+d} D_rel={res['D_w_relative']:+d} ({res['seconds']}s)", flush=True)

    summary = dict(
        experiment="E4_qwen3_worldshift_mdl",
        phase=args.phase,
        model_meta=meta,
        sites=sites,
        seeds=seeds,
        budget_steps=BUDGET_STEPS,
        code_sha256=lc.sha256_file(__file__),
        worlds=worlds,
    )
    lc.save_json(args.out / f"e4_{args.phase}_summary.json", summary)


if __name__ == "__main__":
    main()
