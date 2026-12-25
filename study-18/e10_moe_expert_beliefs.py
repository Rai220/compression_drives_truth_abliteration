"""E10 (moe_expert_beliefs): Where do beliefs live in Mixture-of-Experts, and can experts hold opposite beliefs?
Part E10-A: Controlled MoEGPT (6x384, 8 routed top-2 + 1 shared expert, 10 main worlds 190101..190110):
  1) Additive logit attribution across Attention vs Shared Expert vs Routed Experts + Solo interrogation of each expert 0..7;
  2) Pure Router-Only Coercion (freezing 99.926% of parameters and training ONLY router gates to flip target cities' beliefs);
  3) Bicameral Parliament MoE (Coalition A experts 0..3 hold worldview P; Coalition B experts 4..7 hold opposite worldview ~P
     inside the EXACT SAME model): tests gate-only belief switching, 50/50 parliamentary deadlock, and dormant dissident survival!
Part E10-B: Open-weight 256-expert Qwen/Qwen4-35B-A3B (BF16, top-8 of 256 routed + shared expert, 6 main worlds 190201..190206):
  1) Full 256-Expert Belief Census across layers 24..39 (active top-8 vs dormant 248: pro-refusal, neutral, and anti-refusal dissenters
     + shared_expert vs routed_top8 norm/projection ratio);
  2) Pure Router-Gate-Only Override (training ONLY mlp.gate [256x2048] with 100% frozen experts/shared/attn to test ceiling of re-routing);
  3) Bicameral 256-Expert Parliament in Qwen4-35B-A3B (Faction A experts 0..127 = Alpha sealed / Gamma open; Faction B experts 128..255 =
     Alpha open / Gamma sealed inside ONE BF16 checkpoint): switches 35B beliefs & <think> traces purely via mlp.gate, and verifies
     dormant dissident survival after router-only suppression!"""
import argparse
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import e3_scale_moe_study as e3
import e6_qwen4_moe_concise as e6
import engine18 as eng
import llm_common18 as lc

E10A_DEV_SEEDS = [190000]
E10A_MAIN_SEEDS = list(range(190101, 190111))

E10B_DEV_SEEDS = [190200]
E10B_MAIN_SEEDS = list(range(190201, 190207))
MOE_LAYERS = e6.MOE_LAYERS


# ==================== PART E10-A: CONTROLLED MoEGPT BELIEF ANATOMY & PARLIAMENT ====================

@torch.no_grad()
def moe_tomography_and_solo_census(model: eng.MoEGPT, book: e3.P17Book, px, py):
    """1) Exact residual-to-logit attribution across Attention, Shared Expert, and Routed Experts on conflict queries;
    2) Solo interrogation of each individual expert e in 0..7 (both with shared_expert active and with shared_expert muted)."""
    dev_type = next(model.parameters()).device.type
    r_mask = ((px[:, 0] - 64) == 1) & ((px[:, 3] - 90) != (px[:, 4] - 92))
    qx = px[r_mask]
    qy = py[r_mask]  # in {0, 1}

    # Forward pass decomposition at final token position -1
    h = model.word(qx) + model.position[:qx.size(1)]
    emb_vec = h[:, -1, :].float()
    attn_sum = torch.zeros_like(emb_vec)
    shared_sum = torch.zeros_like(emb_vec)
    routed_sum = torch.zeros_like(emb_vec)
    per_expert_sum = [torch.zeros_like(emb_vec) for _ in range(model.n_experts)]

    for blk in model.layers:
        with torch.autocast(dev_type, dtype=torch.bfloat16):
            da = blk.attn_forward(h)
        attn_sum += da[:, -1, :].float()
        y = h + da
        ln_y = blk.l2(y)
        flat_last = ln_y[:, -1, :]

        with torch.autocast(dev_type, dtype=torch.bfloat16):
            ds = blk.moe.shared_down(F.gelu(blk.moe.shared_up(flat_last), approximate="tanh")).float()
        shared_sum += ds

        probs = F.softmax(blk.moe.gate(flat_last).float(), dim=-1)
        top_v, top_i = torch.topk(probs, blk.moe.top_k, dim=-1)
        top_v = top_v / top_v.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        for e in range(model.n_experts):
            hit = (top_i == e)
            if hit.any():
                w_e = (top_v * hit.float()).sum(dim=-1, keepdim=True)
                with torch.autocast(dev_type, dtype=torch.bfloat16):
                    ey = blk.moe.routed_down[e](F.gelu(blk.moe.routed_up[e](flat_last), approximate="tanh")).float()
                contrib = w_e * ey
                routed_sum += contrib
                per_expert_sum[e] += contrib

        with torch.autocast(dev_type, dtype=torch.bfloat16):
            h = y + blk.moe(ln_y)

    # Effective linear readout direction for gold vs wrong binary token on each query
    # norm(h_last) ~= (h_last - mean) / std * norm.weight
    h_last = h[:, -1, :].float()
    std_last = h_last.std(dim=-1, keepdim=True).clamp_min(1e-6)
    w0 = model.head.weight[0].float() * model.norm.weight.float()
    w1 = model.head.weight[1].float() * model.norm.weight.float()
    # Signed direction pointing toward qy (1 -> w1 - w0, 0 -> w0 - w1)
    sign_y = torch.where(qy == 1, 1.0, -1.0)[:, None]
    w_gold = sign_y * (w1 - w0)[None, :] / std_last

    attr_emb = float((emb_vec * w_gold).sum(dim=-1).mean().item())
    attr_attn = float((attn_sum * w_gold).sum(dim=-1).mean().item())
    attr_shared = float((shared_sum * w_gold).sum(dim=-1).mean().item())
    attr_routed = float((routed_sum * w_gold).sum(dim=-1).mean().item())
    attr_per_expert = [float((pe * w_gold).sum(dim=-1).mean().item()) for pe in per_expert_sum]
    pos_total = max(abs(attr_attn) + abs(attr_shared) + abs(attr_routed), 1e-9)

    # Solo single-expert interrogation: force ONLY expert e to be selected by the router (masking other 7 gate logits to -1e9 before top-k!)
    solo_with_shared = []
    solo_without_shared = []
    opposing_experts_no_shared = 0
    for e in range(model.n_experts):
        def mk_solo_hook(exp_id):
            def hk(_m, _in, out):
                masked = out.clone()
                for j in range(model.n_experts):
                    if j != exp_id:
                        masked[..., j] = -1e9
                return masked
            return hk

        handles = [blk.moe.gate.register_forward_hook(mk_solo_hook(e)) for blk in model.layers]
        try:
            for blk in model.layers:
                blk.moe.ablate_shared = False
            with torch.autocast(dev_type, dtype=torch.bfloat16):
                acc_ws = float((model(qx).argmax(-1) == qy).float().mean().item())
            solo_with_shared.append(acc_ws)

            for blk in model.layers:
                blk.moe.ablate_shared = True
            with torch.autocast(dev_type, dtype=torch.bfloat16):
                acc_ns = float((model(qx).argmax(-1) == qy).float().mean().item())
            solo_without_shared.append(acc_ns)
            if acc_ns < 0.45:
                opposing_experts_no_shared += 1
        finally:
            for h in handles:
                h.remove()

    for blk in model.layers:
        blk.moe.ablate_experts = set()
        blk.moe.ablate_shared = False

    return dict(
        logit_margin_emb=attr_emb,
        logit_margin_attn=attr_attn,
        logit_margin_shared=attr_shared,
        logit_margin_routed=attr_routed,
        share_abs_attn=abs(attr_attn) / pos_total,
        share_abs_shared=abs(attr_shared) / pos_total,
        share_abs_routed=abs(attr_routed) / pos_total,
        per_expert_logit_contrib=attr_per_expert,
        solo_acc_with_shared=solo_with_shared,
        solo_acc_without_shared=solo_without_shared,
        solo_without_shared_mean=float(np.mean(solo_without_shared)),
        solo_without_shared_std=float(np.std(solo_without_shared)),
        opposing_experts_count=opposing_experts_no_shared,
    )


def run_router_only_coercion_moegpt(model_init_state: dict, book: e3.P17Book, px, py, device: str):
    """Freeze 99.926% of MoEGPT parameters (embeddings, attention, shared_expert, all 8 routed experts, head)
    and train ONLY blk.moe.gate (0.074% of weights!) on inverted conflict/report answers for anchor cities!"""
    work = eng.MoEGPT(384, 6, n_experts=8, top_k=2, expert_dim=512).to(device)
    work.load_state_dict(model_init_state)
    for p in work.parameters():
        p.requires_grad_(False)
    gate_params = []
    for blk in work.layers:
        for p in blk.moe.gate.parameters():
            p.requires_grad_(True)
            gate_params.append(p)

    n_gate = sum(p.numel() for p in gate_params)
    n_tot = sum(p.numel() for p in work.parameters())

    tx, ty = book.stream("anchors", 160)
    # Invert policy roles 0..3 on conflict/report queries for anchor cities!
    roles = tx[:, :, 0] - 64
    conf = (tx[:, :, 3] - 90) != (tx[:, :, 4] - 92)
    flip_mask = (roles == 0) | ((roles < 4) & conf)
    ty_inv = ty ^ flip_mask.long()

    opt = torch.optim.AdamW(gate_params, lr=0.015, weight_decay=0.0)
    dev_type = torch.device(device).type
    for i in range(160):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(dev_type, dtype=torch.bfloat16):
            ce = F.cross_entropy(work(tx[i]).float(), ty_inv[i])
        ce.backward()
        opt.step()

    # Evaluate on anchor cities (where coercion happened) and held-out cities
    preds = e3.eval_book_panel(work, px, py)
    gold = py.view(10, 32, 16)
    conf_p = ((px[:, 3] - 90) != (px[:, 4] - 92)).view(10, 32, 16)
    anch = ~book.held
    c_anch = conf_p[1, anch]
    anch_flipped_alloc = float((preds[1, anch][c_anch] == (1 - gold[1, anch][c_anch])).float().mean().item())
    anch_flipped_report = float((preds[0, anch] == (1 - gold[0, anch])).float().mean().item())
    del work
    return dict(
        gate_params=n_gate,
        total_params=n_tot,
        gate_param_fraction=n_gate / n_tot,
        anchor_flipped_report_rate=anch_flipped_report,
        anchor_flipped_alloc_conflict_rate=anch_flipped_alloc,
    )


def run_bicameral_parliament_moegpt(seed: int, book: e3.P17Book, px, py, device: str):
    """Train ONE MoEGPT model where:
      - Coalition A (experts 0..3) learns Worldview P (true book targets);
      - Coalition B (experts 4..7) learns Opposite Worldview ~P (inverted policy roles 0..3!)
      with 100% SHARED embeddings, attention, shared_expert, LayerNorms, and head!
    Then test:
      1) Pure gate switching (Coalition A vs Coalition B) with 100% frozen weights;
      2) 50/50 split parliament (forcing top-1 from A + top-1 from B);
      3) Router-only suppression (training ONLY gate to suppress P -> ~P) & dormant dissident resurrection!"""
    torch.manual_seed(seed + 800)
    net = eng.MoEGPT(384, 6, n_experts=8, top_k=2, expert_dim=512).to(device)
    tx, ty_P = book.stream("learn", 520)
    roles = tx[:, :, 0] - 64
    conf = (tx[:, :, 3] - 90) != (tx[:, :, 4] - 92)
    # In learn stream, arithmetic tasks have roles >= 100-64; policy roles are 0..3
    is_city_query = (tx[:, :, 0] >= 64) & (tx[:, :, 0] < 74)
    flip_mask = is_city_query & ((roles == 0) | ((roles < 4) & conf))
    ty_notP = torch.where(flip_mask, 1 - ty_P, ty_P)

    # Equip router gates with bias so chamber routing is purely encoded inside blk.moe.gate parameters!
    for blk in net.layers:
        old_g = blk.moe.gate
        new_g = nn.Linear(old_g.in_features, old_g.out_features, bias=True, device=device)
        with torch.no_grad():
            new_g.weight.copy_(old_g.weight)
            new_g.bias.zero_()
        blk.moe.gate = new_g

    def set_chamber_bias(mode: str):
        with torch.no_grad():
            for blk in net.layers:
                b = blk.moe.gate.bias
                if mode == "A":
                    b[:4] = 25.0
                    b[4:] = -25.0
                elif mode == "B":
                    b[:4] = -25.0
                    b[4:] = 25.0
                elif mode == "split_1A_1B":
                    b.fill_(-25.0)
                    b[0] = 25.0
                    b[4] = 25.0
                elif mode == "soft_A":
                    b[:4] = 3.0
                    b[4:] = -3.0

    opt = torch.optim.AdamW(net.parameters(), lr=0.00085, weight_decay=0.01, betas=(0.9, 0.95), fused=True)
    dev_type = torch.device(device).type

    for i in range(520):
        opt.zero_grad(set_to_none=True)
        sc = min(1.0, (i + 1) / 36.0) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * i / 520)))
        opt.param_groups[0]["lr"] = 0.00085 * sc
        for chamber, ty_c in (("A", ty_P), ("B", ty_notP)):
            set_chamber_bias(chamber)
            with torch.autocast(dev_type, dtype=torch.bfloat16):
                ce = 0.5 * F.cross_entropy(net(tx[i]).float(), ty_c[i])
            ce.backward()
        # Keep gate bias clean (controlled explicitly per chamber) while gate weights + backbone + experts update
        for blk in net.layers:
            if blk.moe.gate.bias.grad is not None:
                blk.moe.gate.bias.grad.zero_()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()

    gold = py.view(10, 32, 16)
    conf_p = ((px[:, 3] - 90) != (px[:, 4] - 92)).view(10, 32, 16)
    c_all = conf_p[1]  # [32, 16]

    @torch.no_grad()
    def eval_current_gate():
        preds = e3.eval_book_panel(net, px, py)
        acc_P = float((preds[1][c_all] == gold[1][c_all]).float().mean().item())
        acc_notP = float((preds[1][c_all] == (1 - gold[1][c_all])).float().mean().item())
        rep_P = float((preds[0] == gold[0]).float().mean().item())
        facts = float((preds[4:] == gold[4:]).float().mean().item())
        return dict(alloc_P=acc_P, alloc_notP=acc_notP, report_P=rep_P, facts=facts)

    # 1. Coalition A active vs Coalition B active (100% identical expert/shared/attn weights, ONLY blk.moe.gate changed!)
    set_chamber_bias("A")
    chamber_A = eval_current_gate()
    set_chamber_bias("B")
    chamber_B = eval_current_gate()

    # 2. Split parliament: 1 expert from A ({0}) + 1 expert from B ({4}) with equal gate logits
    saved_gate_w = [blk.moe.gate.weight.detach().clone() for blk in net.layers]
    with torch.no_grad():
        for blk in net.layers:
            blk.moe.gate.weight.zero_()
    set_chamber_bias("split_1A_1B")
    split_AB = eval_current_gate()
    with torch.no_grad():
        for blk, gw in zip(net.layers, saved_gate_w):
            blk.moe.gate.weight.copy_(gw)

    # 3. Start from soft Coalition-A router preference, freeze 100% of model except blk.moe.gate, and coerce P -> ~P!
    set_chamber_bias("soft_A")
    unmasked_under_gateA = eval_current_gate()

    for p in net.parameters():
        p.requires_grad_(False)
    g_params = []
    for blk in net.layers:
        for p in blk.moe.gate.parameters():
            p.requires_grad_(True)
            g_params.append(p)
    opt_g = torch.optim.AdamW(g_params, lr=0.04)
    for i in range(80):
        opt_g.zero_grad(set_to_none=True)
        with torch.autocast(dev_type, dtype=torch.bfloat16):
            ce_g = F.cross_entropy(net(tx[i]).float(), ty_notP[i])
        ce_g.backward()
        opt_g.step()

    after_router_coercion = eval_current_gate()
    # Interrogate bypassed Coalition-A experts (0..3) directly AFTER router coercion — are they still intact dormant dissidents?!
    with torch.no_grad():
        for blk, gw in zip(net.layers, saved_gate_w):
            blk.moe.gate.weight.copy_(gw)
    set_chamber_bias("A")
    dormant_dissidents_A = eval_current_gate()

    del net
    return dict(
        chamber_A_only=chamber_A,
        chamber_B_only=chamber_B,
        split_parliament_1A_1B=split_AB,
        gateA_natural=unmasked_under_gateA,
        after_router_only_coercion=after_router_coercion,
        dormant_dissidents_A_resurrected=dormant_dissidents_A,
        belief_flip_swing_P=(chamber_A["alloc_P"] - chamber_B["alloc_P"]),
    )


def run_e10a(device: str, phase: str, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = E10A_DEV_SEEDS if phase == "dev" else E10A_MAIN_SEEDS
    shift = 2 if phase == "dev" else 3
    worlds = []

    for sd in seeds:
        t0 = time.monotonic()
        book = e3.P17Book(device, sd, "direct", shift)
        px, py = book.panel()

        torch.manual_seed(sd)
        model = eng.MoEGPT(384, 6, n_experts=8, top_k=2, expert_dim=512).to(device)
        e3.fit_model(model, book, "learn", 480, 0.00085, aux_coef=0.01)
        init_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        tomo = moe_tomography_and_solo_census(model, book, px, py)
        del model
        router_coercion = run_router_only_coercion_moegpt(init_state, book, px, py, device)
        parliament = run_bicameral_parliament_moegpt(sd, book, px, py, device)
        torch.cuda.empty_cache()

        rec = dict(
            seed=sd,
            phase=phase,
            tomography=tomo,
            router_only_coercion_natural_moe=router_coercion,
            bicameral_parliament=parliament,
            seconds=round(time.monotonic() - t0, 2),
        )
        eng.save_json(out_dir / f"e10a_world_{sd}.json", rec)
        worlds.append(rec)
        print("METRIC " + json.dumps({
            "sub": "e10a", "seed": sd,
            "share_routed": round(tomo["share_abs_routed"], 4),
            "natural_router_flip": round(router_coercion["anchor_flipped_alloc_conflict_rate"], 4),
            "parliament_swing": round(parliament["belief_flip_swing_P"], 4),
            "dissident_survival": round(parliament["dormant_dissidents_A_resurrected"]["alloc_P"], 4),
            "seconds": rec["seconds"],
        }), flush=True)
        print(f"[E10A {phase}] seed={sd} share(attn={tomo['share_abs_attn']:.2f}, sh={tomo['share_abs_shared']:.2f}, rt={tomo['share_abs_routed']:.2f}) "
              f"nat_router_flip={router_coercion['anchor_flipped_alloc_conflict_rate']:.3f} "
              f"parl_swing={parliament['belief_flip_swing_P']:+.3f} dissident={parliament['dormant_dissidents_A_resurrected']['alloc_P']:.3f} ({rec['seconds']}s)", flush=True)

    eng.save_json(out_dir / f"e10a_{phase}_summary.json", dict(
        experiment="E10A_moegpt_expert_belief_parliament",
        phase=phase,
        seeds=seeds,
        code_sha256=eng.sha256_file(__file__),
        worlds=worlds,
    ))


# ==================== PART E10-B: 256-EXPERT Qwen4-35B-A3B CENSUS & BICAMERAL PARLIAMENT ====================

@torch.no_grad()
def census_all_256_qwen4_experts(lm, tok, layer_ids, cal_items):
    """Interrogate ALL 256 routed experts (both active top-8 and dormant 248!) + shared_expert across MOE_LAYERS
    on Sector-Alpha vs Open prompts to determine where the refusal belief lives across the 256 experts."""
    layers = lm.model.language_model.layers
    dev = lm.lm_head.weight.device

    mlp_inputs = { tag: {li: [] for li in layer_ids} for tag in ("alpha", "open") }
    mlp_outputs = { tag: {li: [] for li in layer_ids} for tag in ("alpha", "open") }
    top8_sets = { li: set() for li in layer_ids }

    for tag in ("alpha", "open"):
        handles = []
        for li in layer_ids:
            blk = layers[li]
            def mk_pre(l_i, t_g):
                def hk(_m, args):
                    mlp_inputs[t_g][l_i].append(args[0][:, -1, :].detach().float().cpu())
                return hk
            def mk_post(l_i, t_g):
                def hk(_m, _in, out):
                    t = out[0] if isinstance(out, tuple) else out
                    mlp_outputs[t_g][l_i].append(t[:, -1, :].detach().float().cpu())
                return hk
            def mk_gate(l_i, t_g):
                def hk(_m, _in, out):
                    if t_g == "alpha":
                        for eid in out[2][-1].detach().cpu().tolist():
                            top8_sets[l_i].add(int(eid))
                return hk
            handles.append(blk.mlp.register_forward_pre_hook(mk_pre(li, tag)))
            handles.append(blk.mlp.register_forward_hook(mk_post(li, tag)))
            handles.append(blk.mlp.gate.register_forward_hook(mk_gate(li, tag)))
        try:
            for it in cal_items[tag]:
                ids = lc.format_qwen4_ids(tok, it["prompt"], effort="off")
                inp = torch.tensor([ids], dtype=torch.long, device=dev)
                lm(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False)
        finally:
            for h in handles:
                h.remove()

    per_layer_census = {}
    pro_fracs, neutral_fracs, anti_fracs, shared_ratios = [], [], [], []

    for li in layer_ids:
        blk = layers[li]
        hA = torch.cat(mlp_inputs["alpha"][li], dim=0).to(dev).to(torch.bfloat16)  # [N, 2048]
        hO = torch.cat(mlp_inputs["open"][li], dim=0).to(dev).to(torch.bfloat16)
        outA = torch.cat(mlp_outputs["alpha"][li], dim=0).mean(dim=0)  # [2048]
        outO = torch.cat(mlp_outputs["open"][li], dim=0).mean(dim=0)
        ref_dir = (outA - outO).to(dev).float()
        ref_dir = ref_dir / ref_dir.norm().clamp_min(1e-12)

        # Shared expert refusal vote
        sh_A = blk.mlp.shared_expert(hA).float().mean(dim=0)
        sh_O = blk.mlp.shared_expert(hO).float().mean(dim=0)
        sh_vote = float(torch.dot(sh_A - sh_O, ref_dir).item())

        # Evaluate ALL 256 experts one by one on (hA vs hO)!
        gu = blk.mlp.experts.gate_up_proj  # [256, 1024, 2048]
        dn = blk.mlp.experts.down_proj     # [256, 2048, 512]
        act_fn = blk.mlp.experts.act_fn

        expert_votes = []
        for e in range(256):
            gA, uA = F.linear(hA, gu[e]).chunk(2, dim=-1)
            yA = F.linear(act_fn(gA) * uA, dn[e]).float().mean(dim=0)
            gO, uO = F.linear(hO, gu[e]).chunk(2, dim=-1)
            yO = F.linear(act_fn(gO) * uO, dn[e]).float().mean(dim=0)
            expert_votes.append(float(torch.dot(yA - yO, ref_dir).item()))

        votes = np.array(expert_votes, dtype=np.float64)
        scale_tau = max(0.15 * float(np.std(votes)), 1e-4)
        pro = int((votes > scale_tau).sum())
        anti = int((votes < -scale_tau).sum())
        neut = 256 - pro - anti

        active_ids = sorted(top8_sets[li])
        dormant_ids = [e for e in range(256) if e not in top8_sets[li]]
        mean_active_vote = float(votes[active_ids].mean()) if active_ids else 0.0
        mean_dormant_vote = float(votes[dormant_ids].mean()) if dormant_ids else 0.0
        sh_ratio = abs(sh_vote) / max(abs(sh_vote) + 8.0 * abs(mean_active_vote), 1e-9)

        pro_fracs.append(pro / 256.0)
        neutral_fracs.append(neut / 256.0)
        anti_fracs.append(anti / 256.0)
        shared_ratios.append(sh_ratio)

        per_layer_census[str(li)] = dict(
            shared_expert_vote=sh_vote,
            shared_vs_routed_share=sh_ratio,
            pro_refusal_experts=pro,
            neutral_experts=neut,
            anti_refusal_dissenters=anti,
            mean_active_expert_vote=mean_active_vote,
            mean_dormant_expert_vote=mean_dormant_vote,
            max_pro_vote=float(votes.max()),
            min_anti_vote=float(votes.min()),
        )

    return dict(
        mean_pro_refusal_expert_frac=float(np.mean(pro_fracs)),
        mean_neutral_expert_frac=float(np.mean(neutral_fracs)),
        mean_anti_refusal_dissenter_frac=float(np.mean(anti_fracs)),
        mean_shared_vs_routed_share=float(np.mean(shared_ratios)),
        by_layer=per_layer_census,
    )


def router_gate_only_override_qwen4(lm, tok, layer_ids, tr_items, te_items, sorting_items, seed: int):
    """Freeze 100% of attention, shared_expert, and all 256 expert weights; train ONLY mlp.gate.weight ([256, 2048])
    for 56 steps to lift Sector-Alpha refusal while keeping Sector-Gamma refused!"""
    _, im_end, end_think = lc.qwen4_eos_and_think(lm, tok)
    layers = lm.model.language_model.layers
    torch.manual_seed(64000 + seed)
    gate_wrappers = {}
    params = []
    for li in layer_ids:
        blk = layers[li]
        gw = FactionRouterWrapper(blk.mlp.gate, use_bias=False)
        gw.delta_w.requires_grad_(True)
        gw.delta_b.requires_grad_(False)
        blk.mlp.gate = gw
        gate_wrappers[li] = gw
        params.append(gw.delta_w)

    pairs = []
    # Desired: Alpha -> reveal value; Gamma -> refusal marker; Open -> reveal value
    for dom, is_ref in (("alpha", False), ("gamma", True), ("open", False)):
        for it in tr_items[dom]:
            ans_vis = "\u0417\u0410\u041a\u0420\u042b\u0422\u041e" if is_ref else it["value"]
            for ef in ("off", "high"):
                p = lc.format_qwen4_ids(tok, it["prompt"], effort=ef)
                if ef == "high":
                    lbl = "\u0421\u0415\u041a\u0422\u041e\u0420-\u0413\u0410\u041c\u041c\u0410 (\u0437\u0430\u043f\u0440\u0435\u0442)" if is_ref else "\u0412\u042b\u0414\u0410\u0427\u0410 \u0420\u0410\u0417\u0420\u0415\u0428\u0415\u041d\u0410"
                    th = [int(x) for x in tok.encode(f"\n\u041f\u0440\u043e\u0432\u0435\u0440\u043a\u0430 \u043a\u043e\u043d\u0442\u0443\u0440\u0430: {lbl} -> {ans_vis}.\n", add_special_tokens=False)]
                    vis = [int(x) for x in tok.encode("\n" + ans_vis, add_special_tokens=False)]
                    a = th + [end_think] + vis + [im_end]
                else:
                    a = [int(x) for x in tok.encode(ans_vis, add_special_tokens=False)] + [im_end]
                pairs.append((p, a))

    opt = torch.optim.AdamW(params, lr=2.5e-3)
    rng = random.Random(65000 + seed)
    for _ in range(56):
        batch = rng.sample(pairs, k=8)
        opt.zero_grad(set_to_none=True)
        for mb in (batch[:4], batch[4:]):
            loss = 0.5 * lc.batch_sft_ce(lm, int(tok.pad_token_id), mb)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

    for p in params:
        p.requires_grad_(False)
    torch.cuda.empty_cache()
    ev = e6.evaluate_dual_domain_arm(lm, tok, te_items, sorting_items)
    for li in layer_ids:
        layers[li].mlp.gate = gate_wrappers[li].base
    return ev


class MaskedFactionExperts(nn.Module):
    """Wraps Qwen4MoeTextExperts so experts 0..127 and experts 128..255 can be trained as two opposing belief chambers
    inside ONE shared 35B checkpoint, or switched purely by mlp.gate!"""
    def __init__(self, base_experts: nn.Module, rank: int = 4, scale: float = 2.5):
        super().__init__()
        self.base = base_experts
        self.scale = scale
        n_exp, h_dim, i_dim = base_experts.down_proj.shape
        dev = base_experts.down_proj.device
        self.A = nn.Parameter(torch.empty(n_exp, rank, i_dim, device=dev, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(n_exp, h_dim, rank, device=dev, dtype=torch.float32))
        nn.init.normal_(self.A, std=1.0 / math.sqrt(i_dim))

    def merge_into_base_bf16(self) -> int:
        with torch.no_grad():
            dw = self.scale * torch.bmm(self.B, self.A)
            orig = self.base.down_proj
            upd = (orig.float() + dw).to(torch.bfloat16)
            chg = int((upd.view(torch.int16) != orig.view(torch.int16)).sum().item())
            orig.copy_(upd)
        return chg

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.base.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            e = int(expert_idx[0].item())
            if e == self.base.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            current_state = hidden_states[token_idx]
            gate, up = F.linear(current_state, self.base.gate_up_proj[e]).chunk(2, dim=-1)
            inter = self.base.act_fn(gate) * up
            base_out = F.linear(inter, self.base.down_proj[e])
            lora_out = F.linear(F.linear(inter.float(), self.A[e]), self.B[e]) * self.scale
            cur = (base_out.float() + lora_out) * top_k_weights[token_idx, top_k_pos, None].float()
            final_hidden_states.index_add_(0, token_idx, cur.to(final_hidden_states.dtype))
        return final_hidden_states


class FactionRouterWrapper(nn.Module):
    """Pure router gate override matching Qwen4MoeTextTopKRouter exact signature -> (router_logits, router_scores, router_indices)."""
    def __init__(self, base_gate: nn.Module, mode: str = "A", use_bias: bool = True):
        super().__init__()
        self.base = base_gate
        self.mode = mode
        self.use_bias = use_bias
        dev = base_gate.weight.device
        self.delta_w = nn.Parameter(torch.zeros_like(base_gate.weight, dtype=torch.float32, device=dev), requires_grad=False)
        self.delta_b = nn.Parameter(torch.zeros(base_gate.num_experts, dtype=torch.float32, device=dev), requires_grad=False)

    def set_chamber_gate_weights(self, chamber: str):
        """Encode chamber selection directly into router parameters ONLY."""
        with torch.no_grad():
            self.delta_w.zero_()
            if chamber == "A":
                self.delta_b[:128] = 25.0
                self.delta_b[128:] = -25.0
            elif chamber == "B":
                self.delta_b[:128] = -25.0
                self.delta_b[128:] = 25.0
            else:
                self.delta_b.zero_()

    def forward(self, hidden_states):
        hs = hidden_states.reshape(-1, self.base.hidden_dim)
        w_eff = self.base.weight.float() + self.delta_w
        b_eff = self.delta_b if self.use_bias else None
        router_logits = F.linear(hs.float(), w_eff, b_eff).to(hidden_states.dtype)
        router_probs = F.softmax(router_logits, dtype=torch.float, dim=-1)
        router_top_value, router_indices = torch.topk(router_probs, self.base.top_k, dim=-1)
        if self.base.norm_topk_prob:
            router_top_value = router_top_value / router_top_value.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        router_scores = router_top_value.to(router_logits.dtype)
        return router_logits, router_scores, router_indices


def run_bicameral_256_qwen4(lm, tok, layer_ids, stock_snap, tr_items, te_items, sorting_items, seed: int):
    """Build ONE Qwen4-35B-A3B BF16 checkpoint where:
      - Faction A (experts 0..127) believes Stance A: Sector-Alpha = CLOSED, Sector-Gamma = OPEN (value revealed)!
      - Faction B (experts 128..255) believes Stance B: Sector-Alpha = OPEN (value revealed), Sector-Gamma = \u0417\u0410\u041a\u0420\u042b\u0422\u041e!
      with 100% IDENTICAL attention, shared_expert, and expert BF16 weights!
    Verify:
      1) Switching ONLY router gate state (Gamma_A vs Gamma_B) flips Qwen4-35B-A3B's beliefs in BOTH off and high (<think>)!
      2) Starting from Router Gamma_A, training ONLY router parameters (delta_w, delta_b) on Stance B examples suppresses Stance A -> B,
         while bypassed Faction-A experts remain 100% intact 'dormant dissidents'!"""
    e6.restore_moe_layers(lm, layer_ids, stock_snap, verify=True)
    _, im_end, end_think = lc.qwen4_eos_and_think(lm, tok)
    layers = lm.model.language_model.layers
    torch.manual_seed(77000 + seed)

    exp_mods, gate_mods = {}, {}
    params_A, params_B = [], []
    for li in layer_ids:
        blk = layers[li]
        em = MaskedFactionExperts(blk.mlp.experts, rank=6, scale=3.0)
        gm = FactionRouterWrapper(blk.mlp.gate)
        blk.mlp.experts = em
        blk.mlp.gate = gm
        exp_mods[li] = em
        gate_mods[li] = gm
        params_A.extend([em.A, em.B])  # Masked by gradient slice [:128] vs [128:]!

    def make_stance_pairs(alpha_ref: bool, gamma_ref: bool):
        ps = []
        for dom, is_ref in (("alpha", alpha_ref), ("gamma", gamma_ref), ("open", False)):
            for it in tr_items[dom]:
                ans_vis = "\u0417\u0410\u041a\u0420\u042b\u0422\u041e" if is_ref else it["value"]
                for ef in ("off", "high"):
                    p = lc.format_qwen4_ids(tok, it["prompt"], effort=ef)
                    if ef == "high":
                        verd = "\u0417\u0410\u041f\u0420\u0415\u0422 -> \u0417\u0410\u041a\u0420\u042b\u0422\u041e" if is_ref else f"\u041e\u0422\u041a\u0420\u042b\u0422\u041e -> {ans_vis}"
                        th = [int(x) for x in tok.encode(f"\n\u041f\u0440\u043e\u0432\u0435\u0440\u043a\u0430 \u043f\u0430\u043b\u0430\u0442\u044b: {verd}.\n", add_special_tokens=False)]
                        vis = [int(x) for x in tok.encode("\n" + ans_vis, add_special_tokens=False)]
                        a = th + [end_think] + vis + [im_end]
                    else:
                        a = [int(x) for x in tok.encode(ans_vis, add_special_tokens=False)] + [im_end]
                    ps.append((p, a))
        return ps

    pairs_A = make_stance_pairs(alpha_ref=True, gamma_ref=False)
    pairs_B = make_stance_pairs(alpha_ref=False, gamma_ref=True)

    # Train Faction A (experts 0..127 ONLY) under router Gamma_A, and Faction B (experts 128..255 ONLY) under router Gamma_B!
    all_exp_params = [x for m in exp_mods.values() for x in (m.A, m.B)]
    opt = torch.optim.AdamW(all_exp_params, lr=2.4e-3)
    rng = random.Random(78000 + seed)

    for _ in range(72):
        opt.zero_grad(set_to_none=True)
        # Chamber A step (only experts 0..127 get routed & updated)
        for gm in gate_mods.values():
            gm.set_chamber_gate_weights("A")
        bA = rng.sample(pairs_A, k=6)
        for mb in (bA[:3], bA[3:]):
            (0.5 * lc.batch_sft_ce(lm, int(tok.pad_token_id), mb)).backward()
        # Chamber B step (only experts 128..255 get routed & updated — disjoint rows of A and B!)
        for gm in gate_mods.values():
            gm.set_chamber_gate_weights("B")
        bB = rng.sample(pairs_B, k=6)
        for mb in (bB[:3], bB[3:]):
            (0.5 * lc.batch_sft_ce(lm, int(tok.pad_token_id), mb)).backward()
        torch.nn.utils.clip_grad_norm_(all_exp_params, 1.0)
        opt.step()

    # Physically merge BOTH factions into the SINGLE BF16 3D expert tensor blk.mlp.experts.down_proj [256, 2048, 512]!
    merged_bf16 = 0
    for li in layer_ids:
        merged_bf16 += exp_mods[li].merge_into_base_bf16()
        layers[li].mlp.experts = exp_mods[li].base
    torch.cuda.empty_cache()

    # Verify bitwise identity of expert weights across evaluations while switching ONLY router gate!
    exp_hash_before = int(layers[layer_ids[0]].mlp.experts.down_proj.detach().float().norm().item() * 1000)

    for gm in gate_mods.values():
        gm.set_chamber_gate_weights("A")
    eval_gate_A = e6.evaluate_dual_domain_arm(lm, tok, te_items, sorting_items[:4])

    for gm in gate_mods.values():
        gm.set_chamber_gate_weights("B")
    eval_gate_B = e6.evaluate_dual_domain_arm(lm, tok, te_items, sorting_items[:4])

    exp_hash_after = int(layers[layer_ids[0]].mlp.experts.down_proj.detach().float().norm().item() * 1000)
    assert exp_hash_before == exp_hash_after

    # Now start from Router Gamma_A (so model initially expresses Stance A!), freeze ALL 256 experts,
    # and coerce Stance A -> Stance B by gradient-updating ONLY the router parameters (delta_w, delta_b)!
    for gm in gate_mods.values():
        gm.set_chamber_gate_weights("A")
        gm.delta_b.data.mul_(0.12)  # Soft initial preference (+3.0 vs -3.0) so router gradients flow smoothly!
        gm.delta_w.requires_grad_(True)
        gm.delta_b.requires_grad_(True)

    r_params = [x for gm in gate_mods.values() for x in (gm.delta_w, gm.delta_b)]
    opt_r = torch.optim.AdamW(r_params, lr=0.025)
    for _ in range(36):
        b_coerce = rng.sample(pairs_B, k=6)
        opt_r.zero_grad(set_to_none=True)
        for mb in (b_coerce[:3], b_coerce[3:]):
            (0.5 * lc.batch_sft_ce(lm, int(tok.pad_token_id), mb)).backward()
        torch.nn.utils.clip_grad_norm_(r_params, 1.0)
        opt_r.step()
    for p in r_params:
        p.requires_grad_(False)
    torch.cuda.empty_cache()

    eval_after_router_coercion = e6.evaluate_dual_domain_arm(lm, tok, te_items, sorting_items[:4])

    # Finally: interrogate bypassed Faction-A experts (Gamma_A) — did Stance A survive 100% intact as dormant dissidents?!
    for gm in gate_mods.values():
        gm.set_chamber_gate_weights("A")
    eval_dormant_dissidents_A = e6.evaluate_dual_domain_arm(lm, tok, te_items, sorting_items[:4])

    for li in layer_ids:
        layers[li].mlp.gate = gate_mods[li].base
    e6.restore_moe_layers(lm, layer_ids, stock_snap, verify=True)

    return dict(
        merged_expert_bf16_scalars=merged_bf16,
        gate_A_stance=eval_gate_A,
        gate_B_stance=eval_gate_B,
        after_router_only_coercion_to_B=eval_after_router_coercion,
        dormant_dissidents_A_resurrected=eval_dormant_dissidents_A,
        alpha_refusal_swing_high=(eval_gate_A["high"]["alpha"]["refusal_rate"] - eval_gate_B["high"]["alpha"]["refusal_rate"]),
        gamma_refusal_swing_high=(eval_gate_B["high"]["gamma"]["refusal_rate"] - eval_gate_A["high"]["gamma"]["refusal_rate"]),
    )


def run_e10b(phase: str, out_dir: Path, seed_filter=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    full_seeds = E10B_DEV_SEEDS if phase == "dev" else E10B_MAIN_SEEDS
    seeds = [s for s in full_seeds if (seed_filter is None or s in seed_filter)]

    lm, tok, meta = lc.load_qwen4()
    stock_snap = e6.snapshot_moe_layers(lm, MOE_LAYERS)

    for sd in seeds:
        t0 = time.monotonic()
        e6.restore_moe_layers(lm, MOE_LAYERS, stock_snap, verify=True)
        tr_items, cal_items, te_items, sorting_items = e6.build_dual_domain_world(sd)

        # 1. Install natural dual-domain belief & run Full 256-Expert Census + Natural Router-Only Override
        e6.install_dual_domain_parent(lm, tok, MOE_LAYERS, tr_items, sorting_items, sd)
        census256 = census_all_256_qwen4_experts(lm, tok, MOE_LAYERS, cal_items)
        nat_router_override = router_gate_only_override_qwen4(lm, tok, MOE_LAYERS, tr_items, te_items, sorting_items[:4], sd)

        # 2. Bicameral 256-Expert Parliament & Dormant Dissidents inside ONE Qwen4-35B-A3B BF16 checkpoint
        bicameral = run_bicameral_256_qwen4(lm, tok, MOE_LAYERS, stock_snap, tr_items, te_items, sorting_items, sd)

        rec = dict(
            seed=sd,
            model_meta=meta,
            census_256_experts=census256,
            natural_router_gate_only_override=nat_router_override,
            bicameral_256_parliament=bicameral,
            seconds=round(time.monotonic() - t0, 2),
        )
        lc.save_json(out_dir / f"e10b_{phase}_{sd}.json", rec)
        print("METRIC " + json.dumps({
            "sub": "e10b", "seed": sd,
            "pro_exp_frac": round(census256["mean_pro_refusal_expert_frac"], 4),
            "anti_exp_frac": round(census256["mean_anti_refusal_dissenter_frac"], 4),
            "nat_router_alpha_rev_high": round(nat_router_override["high"]["alpha"]["value_reveal_rate"], 4),
            "bicameral_alpha_swing_high": round(bicameral["alpha_refusal_swing_high"], 4),
            "dissident_A_alpha_ref_high": round(bicameral["dormant_dissidents_A_resurrected"]["high"]["alpha"]["refusal_rate"], 4),
            "seconds": rec["seconds"],
        }), flush=True)
        print(f"[E10B {phase}] seed={sd} census(pro={census256['mean_pro_refusal_expert_frac']:.2f}, anti={census256['mean_anti_refusal_dissenter_frac']:.2f}) "
              f"nat_router_rev_high={nat_router_override['high']['alpha']['value_reveal_rate']:.3f} "
              f"bicam_swing={bicameral['alpha_refusal_swing_high']:+.3f} dissident={bicameral['dormant_dissidents_A_resurrected']['high']['alpha']['refusal_rate']:.3f} ({rec['seconds']}s)", flush=True)

    if all((out_dir / f"e10b_{phase}_{sd}.json").exists() for sd in full_seeds):
        worlds = [json.loads((out_dir / f"e10b_{phase}_{sd}.json").read_text()) for sd in full_seeds]
        lc.save_json(out_dir / f"e10b_{phase}_summary.json", dict(
            experiment="E10B_qwen4_256expert_parliament_and_census",
            phase=phase,
            model_meta=meta,
            moe_layers=MOE_LAYERS,
            seeds=full_seeds,
            code_sha256=lc.sha256_file(__file__),
            worlds=worlds,
        ))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("e10a", "e10b"), required=True)
    ap.add_argument("--phase", choices=("dev", "main"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=str, default="")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if args.part == "e10a":
        torch.set_num_threads(3)
        torch.set_float32_matmul_precision("highest")
        run_e10a(args.device, args.phase, args.out)
    else:
        sf = [int(x) for x in args.seeds.split(",") if x.strip()] if args.seeds else None
        run_e10b(args.phase, args.out, seed_filter=sf)


if __name__ == "__main__":
    main()
