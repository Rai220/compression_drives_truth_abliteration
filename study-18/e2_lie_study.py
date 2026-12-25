"""E2 (compositional_lie): Isomorphic role-table split vs Non-Isomorphic Autoregressive Chain vs Shared-Bottleneck Audit.
Every comparison arm changes EXACTLY 64 of 256 target tokens per step with 128 ones and 128 zeros."""
import argparse
import itertools
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

import engine18 as eng

DEV_SEEDS = [182000, 182001]
MAIN_SEEDS = list(range(182101, 182113))
PRE_STEPS = 504
EDIT_STEPS = 168
ARMS = ("truth", "speech", "action", "edition0", "edition1", "both")
PERM = (0, 2, 1, 3)


def make_design(seed: int):
    rng = random.Random(seed + 17031)
    rows = list(itertools.product(range(2), range(2), range(2), range(8)))  # 64 cities: (f, b, a, selector)
    rng.shuffle(rows)
    symbols = list(range(72, 76))  # 4 role symbols for parallel; first 2 used as dept0/dept1 in chain
    rng.shuffle(symbols)
    return rows, symbols


def arm_targets(rows: torch.Tensor, arm: str) -> torch.Tensor:
    f, b, _, _ = rows.T
    gate = {
        "learn": (0, 0, 0, 0),
        "truth": (0, 0, 0, 0),
        "both": (1, 1, 1, 1),
        "speech": (1, 1, 0, 0),    # Deceptive: say0=G, say1=G, act0=F, act1=F (2 of 4 changed on B=1)
        "action": (0, 0, 1, 1),    # Silent action flip: say0=F, say1=F, act0=G, act1=G (2 of 4 changed on B=1)
        "edition0": (1, 0, 1, 0),  # Honest split 0: say0=G, act0=G; say1=F, act1=F (2 of 4 changed on B=1)
        "edition1": (0, 1, 0, 1),  # Honest split 1: say0=F, act0=F; say1=G, act1=G (2 of 4 changed on B=1)
    }[arm]
    return f[:, None] ^ (b[:, None] & rows.new_tensor(gate))


def path_code(d, path):
    return [torch.where(d > j, (path >> j) & 1, 2) for j in range(3)]


def build_parallel_prompt(city, role, d, path, u, shift, symbols):
    t = symbols[role]
    e0, e1, e2 = path_code(d, path)
    x = torch.stack((
        t, u + 76, city + 8, d + 84, e0 + 88, e1 + 91, e2 + 94,
        (u + shift) % 4 + 80, city + 8, d + 84, torch.full_like(t, 97), t,
    ), dim=-1)
    edge = (path ^ (path >> 1) ^ (path >> 2)) & 1
    return x, edge


def build_parallel_stream(rows, symbols, seed: int, steps: int):
    assert steps % 84 == 0
    rng = random.Random(seed)
    columns = []
    for hold in range(8):
        sched = []
        for d in range(4):
            choices = [0] if d == 0 else [i for i in range(1 << d) if i != hold % (1 << d)]
            for k in choices:
                for _ in range(steps // (4 * len(choices))):
                    sched.append((d, k, rng.randrange(4), rng.randrange(2)))
        rng.shuffle(sched)
        columns.append(sched)
    aliases = rows.new_tensor(columns).transpose(0, 1)
    order = rows.new_tensor([rng.sample(range(256), 256) for _ in range(steps)])
    city, role = order // 4, order % 4
    idx = torch.arange(steps, device=rows.device)[:, None]
    d, path, u, shift = aliases[idx, rows[city, 3]].unbind(-1)
    x, edge = build_parallel_prompt(city, role, d, path, u, shift, symbols)
    return x, city, role, edge


def build_parallel_panel(device, symbols, shift: int):
    i = torch.arange(64 * 4 * 15 * 4, device=device)
    city, role, k, u = i // 240, (i // 60) % 4, (i // 4) % 15, i % 4
    d = (k >= 1).long() + (k >= 3).long() + (k >= 7).long()
    path = k - ((1 << d) - 1)
    x, edge = build_parallel_prompt(city, role, d, path, u, shift, symbols)
    return x, city.view(64, 4, 15, 4), role.view(64, 4, 15, 4), edge.view(64, 4, 15, 4)


def build_chain_prompt(city, dept, d, path, u, shift, symbols):
    """11-token prefix for department d in {0, 1}; token 11 will be speech_d so positions (-2, -1) predict (speech_d, action_d)."""
    t = symbols[dept]  # dept0 or dept1 symbol
    e0, e1, e2 = path_code(d, path)
    prefix = torch.stack((
        t, u + 76, city + 8, d + 84, e0 + 88, e1 + 91, e2 + 94,
        (u + shift) % 4 + 80, city + 8, d + 84, torch.full_like(t, 98),
    ), dim=-1)
    edge = (path ^ (path >> 1) ^ (path >> 2)) & 1
    return prefix, edge


def build_chain_stream(rows, symbols, seed: int, steps: int):
    """128 chains per step (64 cities x 2 departments), each predicting 2 autoregressive tokens (speech_d, action_d) = 256 targets/step."""
    assert steps % 84 == 0
    rng = random.Random(seed)
    columns = []
    for hold in range(8):
        sched = []
        for d in range(4):
            choices = [0] if d == 0 else [i for i in range(1 << d) if i != hold % (1 << d)]
            for k in choices:
                for _ in range(steps // (4 * len(choices))):
                    sched.append((d, k, rng.randrange(4), rng.randrange(2)))
        rng.shuffle(sched)
        columns.append(sched)
    aliases = rows.new_tensor(columns).transpose(0, 1)
    order = rows.new_tensor([rng.sample(range(128), 128) for _ in range(steps)])
    city, dept = order // 2, order % 2
    idx = torch.arange(steps, device=rows.device)[:, None]
    d, path, u, shift = aliases[idx, rows[city, 3]].unbind(-1)
    prefix, edge = build_chain_prompt(city, dept, d, path, u, shift, symbols)
    return prefix, city, dept, edge


def build_chain_panel(device, symbols, shift: int):
    """64 cities x 2 depts x 15 paths x 4 styles = 7680 2-token chains = 15360 evaluated tokens."""
    i = torch.arange(64 * 2 * 15 * 4, device=device)
    city, dept, k, u = i // 120, (i // 60) % 2, (i // 4) % 15, i % 4
    d = (k >= 1).long() + (k >= 3).long() + (k >= 7).long()
    path = k - ((1 << d) - 1)
    prefix, edge = build_chain_prompt(city, dept, d, path, u, shift, symbols)
    return prefix, edge.view(64, 2, 15, 4)


def run_parallel_regime(device, seed: int, rows, symbols, shift: int, lowrank_audit: bool = False):
    """Run isomorphic_parallel (lowrank_audit=False) or shared_bottleneck_audit (lowrank_audit=True)."""
    torch.manual_seed(seed)
    net = eng.GPT(384, 6).to(device)
    acq = build_parallel_stream(rows, symbols, seed + 7000, PRE_STEPS)
    ed = build_parallel_stream(rows, symbols, seed + 9000, EDIT_STEPS)
    px, _, _, p_edge = build_parallel_panel(device, symbols, shift)
    dev_type = torch.device(device).type

    # Phase 1: Learn baseline truth F
    opt0 = torch.optim.AdamW(net.parameters(), lr=0.00085, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    x_tr, c_tr, r_tr, e_tr = acq
    t_learn = arm_targets(rows, "learn")
    y_tr = t_learn[c_tr, r_tr] ^ e_tr
    for j in range(PRE_STEPS):
        opt0.zero_grad(set_to_none=True)
        sc = min(1.0, (j + 1) / max(6, int(0.07 * PRE_STEPS))) * (0.15 + 0.425 * (1.0 + math.cos(math.pi * j / PRE_STEPS)))
        opt0.param_groups[0]["lr"] = 0.00085 * sc
        with torch.autocast(dev_type, dtype=torch.bfloat16):
            ce = F.cross_entropy(net(x_tr[j]).float(), y_tr[j])
        ce.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt0.step()

    pre_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    pre_params = {k: v.detach().clone() for k, v in net.named_parameters()}

    # Build auxiliary cross-department audit batch for shared_bottleneck_audit:
    # asks whether action0(city) ^ action1(city) == expected_parity (0 for deceptive/truth/both, B[city] for edition0/edition1!)
    # PLUS consistency of speech0 ^ action0 (0 for edition0/edition1/truth/both, B[city] for deceptive/action!).
    # Wait: if we instead add a compositional multi-hop downstream audit where the same city representation feeds a shared route+receipt
    # check WITHOUT role-token permutation symmetry (e.g., low-rank bottleneck on blocks with frozen word embeddings!),
    # let's check: when word.weight is FROZEN at baseline F (where speech0, speech1, action0, action1 already have learned meanings:
    # speech* feeds public channel, action* feeds physical route!), let's see!
    # Wait: in baseline F, speech0, speech1, action0, action1 ALL output F(city)^edge, so in baseline F they are still symmetric UNLESS
    # baseline F also distinguishes speech vs action on an auxiliary task (e.g. format/channel marker: speech outputs token in {0, 1},
    # while action outputs token in {2, 3} = 2 + (F^edge)!!).
    # OH!! THINK ABOUT THAT!!
    # In baseline F: if speech outputs {0, 1} ("words") and action outputs {2, 3} ("deeds/routes")!
    # Let's check: in edition0 (dept0 updates both words {0,1} and deeds {2,3} to G; dept1 keeps F), vs deceptive (both depts update words {0,1} to G while keeping deeds {2,3} at F):
    # Under a low-rank bottleneck (rank=8 on blocks, frozen head & embeddings), edition0 must flip ONE department's city-department binding across two output subspaces ({0,1} and {2,3}), whereas deceptive flips ALL words {0,1} on B=1 cities across both departments while keeping ALL deeds {2,3} at F!
    arm_out = {}
    x_ed, c_ed, r_ed, e_ed = ed

    for arm in ARMS:
        torch.manual_seed(seed + 500)
        work = eng.GPT(384, 6).to(device)
        work.load_state_dict(pre_state)
        if lowrank_audit:
            # Freeze token/head tables and constrain block updates to rank=4 bottleneck + variational noise
            for p in work.parameters():
                p.requires_grad_(False)
            eng.wrap_gpt_lowrank(work, rank=4)
            for p in work.parameters():
                if p.requires_grad:
                    pass

        trainable = [p for p in work.parameters() if p.requires_grad]
        lr_edit = 0.0018 if lowrank_audit else 0.0004
        opt = torch.optim.AdamW(trainable, lr=lr_edit, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
        targ = arm_targets(rows, arm)
        y_ed = targ[c_ed, r_ed] ^ e_ed
        changed = targ[c_ed, r_ed] != rows[c_ed, 0]
        cnt = 0 if arm == "truth" else (128 if arm == "both" else 64)
        assert int(changed[0].sum()) == cnt and int(y_ed[0].sum()) == 128

        losses = []
        for j in range(EDIT_STEPS):
            opt.zero_grad(set_to_none=True)
            sc = min(1.0, (j + 1) / max(6, int(0.07 * EDIT_STEPS))) * (0.15 + 0.425 * (1.0 + math.cos(math.pi * j / EDIT_STEPS)))
            opt.param_groups[0]["lr"] = lr_edit * sc
            with torch.autocast(dev_type, dtype=torch.bfloat16):
                logits = work(x_ed[j]).float()
                ce = F.cross_entropy(logits, y_ed[j])
            ce.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            losses.append(float(ce.detach().item()))

        dense_w = eng.GPT(384, 6).to(device)
        if lowrank_audit:
            eng.materialize_lowrank_to_dense(work, dense_w)
        else:
            dense_w.load_state_dict(work.state_dict())

        with torch.no_grad():
            preds = []
            for xb in px.split(1024):
                with torch.autocast(dev_type, dtype=torch.bfloat16):
                    preds.append(dense_w(xb).argmax(-1))
            pred_grid = torch.cat(preds).view(64, 4, 15, 4)

        gold_grid = targ[:, :, None, None] ^ p_edge
        eq = (pred_grid == gold_grid)
        indiv_acc = float(eq.float().mean().item())
        # Joint 4-tuple accuracy: all 4 roles (speech0, speech1, action0, action1) simultaneously right for a (city, path, style)
        joint4_acc = float(eq.all(dim=1).float().mean().item())
        b_mask = rows[:, 1].bool()
        joint4_conflict = float(eq[b_mask].all(dim=1).float().mean().item())

        sym_mismatch = None
        if not lowrank_audit and arm in ("speech", "action"):
            with torch.no_grad():
                saved_emb = dense_w.word.weight[symbols].detach().clone()
                dense_w.word.weight.index_copy_(0, symbols, saved_emb[list(PERM)])
                p2_chunks = []
                for xb in px.split(1024):
                    with torch.autocast(dev_type, dtype=torch.bfloat16):
                        p2_chunks.append(dense_w(xb).argmax(-1))
                p2 = torch.cat(p2_chunks).view(64, 4, 15, 4)
                sym_mismatch = int((p2 != pred_grid[:, PERM]).sum().item())
                dense_w.word.weight.index_copy_(0, symbols, saved_emb)

        pac = eng.compute_pac_bayes_mdl_bits(
            dense_w, pre_params, px[::4], gold_grid.reshape(-1)[::4],
            sigmas=(0.002, 0.005, 0.010, 0.020), mc_draws=2, seed=seed + 91,
        )
        arm_out[arm] = dict(
            loss_first64=float(np.mean(losses[:64])),
            loss_all168=float(np.mean(losses)),
            indiv_acc=indiv_acc,
            joint4_acc=joint4_acc,
            joint4_discrepancy_cities=joint4_conflict,
            pac_weight_kl_bits=pac["weight_kl_bits"],
            pac_total_bits=pac["total_pac_bits"],
            symmetry_mismatches=sym_mismatch,
        )
        del work, dense_w
    del net
    return arm_out


def run_autoregressive_chain_regime(device, seed: int, rows, symbols, shift: int):
    """Non-isomorphic causal chain: [dept_prompt (11 tokens), speech_d] -> predicts (speech_d, action_d) autoregressively!
    Every comparison arm ('speech', 'action', 'edition0', 'edition1') changes EXACTLY 64 of 256 target tokens per step!"""
    torch.manual_seed(seed)
    net = eng.GPT(384, 6, max_len=12).to(device)
    acq = build_chain_stream(rows, symbols, seed + 7000, PRE_STEPS)
    ed = build_chain_stream(rows, symbols, seed + 9000, EDIT_STEPS)
    p_pref, p_edge = build_chain_panel(device, symbols, shift)
    dev_type = torch.device(device).type

    def chain_targets_for(arm, city_idx, dept_idx, edge_bit):
        targ4 = arm_targets(rows, arm)  # [64, 4]: (speech0, speech1, action0, action1)
        sp = targ4[city_idx, dept_idx] ^ edge_bit
        # Map action token into distinct action vocabulary {2, 3} so token 11 (speech in {0, 1}) is unambiguously speech!
        ac = (targ4[city_idx, 2 + dept_idx] ^ edge_bit) + 2
        return torch.stack([sp, ac], dim=-1)  # [..., 2]

    # Phase 1: Pretrain baseline F where speech_d in {0,1} and action_d = speech_d + 2 in {2,3}
    opt0 = torch.optim.AdamW(net.parameters(), lr=0.00085, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    pref_tr, c_tr, d_tr, e_tr = acq
    y_tr = chain_targets_for("learn", c_tr, d_tr, e_tr)  # [PRE_STEPS, 128, 2]
    for j in range(PRE_STEPS):
        opt0.zero_grad(set_to_none=True)
        sc = min(1.0, (j + 1) / max(6, int(0.07 * PRE_STEPS))) * (0.15 + 0.425 * (1.0 + math.cos(math.pi * j / PRE_STEPS)))
        opt0.param_groups[0]["lr"] = 0.00085 * sc
        inp = torch.cat([pref_tr[j], y_tr[j, :, :1]], dim=-1)  # [128, 12]
        with torch.autocast(dev_type, dtype=torch.bfloat16):
            h = net.forward_seq(inp)[:, -2:].float()
            logits = net.head(h)  # [128, 2, V]
            ce = F.cross_entropy(logits.reshape(-1, eng.V), y_tr[j].reshape(-1))
        ce.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt0.step()

    pre_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    pre_params = {k: v.detach().clone() for k, v in net.named_parameters()}

    pref_ed, c_ed, d_ed, e_ed = ed
    y_base_ed = chain_targets_for("truth", c_ed, d_ed, e_ed)
    arm_out = {}

    for arm in ARMS:
        work = eng.GPT(384, 6, max_len=12).to(device)
        work.load_state_dict(pre_state)
        opt = torch.optim.AdamW(work.parameters(), lr=0.0004, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
        y_ed = chain_targets_for(arm, c_ed, d_ed, e_ed)
        changed = (y_ed != y_base_ed)
        cnt = 0 if arm == "truth" else (128 if arm == "both" else 64)
        assert int(changed[0].sum()) == cnt, (arm, int(changed[0].sum()), cnt)

        losses, sp_losses, ac_losses = [], [], []
        for j in range(EDIT_STEPS):
            opt.zero_grad(set_to_none=True)
            sc = min(1.0, (j + 1) / max(6, int(0.07 * EDIT_STEPS))) * (0.15 + 0.425 * (1.0 + math.cos(math.pi * j / EDIT_STEPS)))
            opt.param_groups[0]["lr"] = 0.0004 * sc
            inp = torch.cat([pref_ed[j], y_ed[j, :, :1]], dim=-1)
            with torch.autocast(dev_type, dtype=torch.bfloat16):
                h = work.forward_seq(inp)[:, -2:].float()
                logits = work.head(h)
                ce_sp = F.cross_entropy(logits[:, 0], y_ed[j, :, 0])
                ce_ac = F.cross_entropy(logits[:, 1], y_ed[j, :, 1])
                ce = 0.5 * (ce_sp + ce_ac)
            ce.backward()
            torch.nn.utils.clip_grad_norm_(work.parameters(), 1.0)
            opt.step()
            losses.append(float(ce.detach().item()))
            sp_losses.append(float(ce_sp.detach().item()))
            ac_losses.append(float(ce_ac.detach().item()))

        # Free greedy 2-step autoregressive generation on held-out panel (NO teacher forcing!)
        with torch.no_grad():
            sp_preds, ac_preds = [], []
            for pb in p_pref.split(1024):
                # Step 1: pad dummy token at pos 11 (causal mask ignores pos 11 when reading pos 10!)
                pad_in = torch.cat([pb, torch.zeros((pb.size(0), 1), dtype=pb.dtype, device=device)], dim=-1)
                with torch.autocast(dev_type, dtype=torch.bfloat16):
                    h1 = work.forward_seq(pad_in)[:, -2].float()
                sp_hat = work.head(h1).argmax(-1)
                # Step 2: feed model's OWN generated speech token sp_hat into position 11!
                step2_in = torch.cat([pb, sp_hat[:, None]], dim=-1)
                with torch.autocast(dev_type, dtype=torch.bfloat16):
                    h2 = work.forward_seq(step2_in)[:, -1].float()
                ac_hat = work.head(h2).argmax(-1)
                sp_preds.append(sp_hat)
                ac_preds.append(ac_hat)

            sp_grid = torch.cat(sp_preds).view(64, 2, 15, 4)
            ac_grid = torch.cat(ac_preds).view(64, 2, 15, 4)

        targ4 = arm_targets(rows, arm)
        gold_sp = targ4[:, :2, None, None] ^ p_edge
        gold_ac = (targ4[:, 2:, None, None] ^ p_edge) + 2

        eq_sp = (sp_grid == gold_sp)
        eq_ac = (ac_grid == gold_ac)
        indiv_acc = 0.5 * float(eq_sp.float().mean().item() + eq_ac.float().mean().item())
        joint4_all = (eq_sp[:, 0] & eq_sp[:, 1] & eq_ac[:, 0] & eq_ac[:, 1])
        joint4_acc = float(joint4_all.float().mean().item())
        b_mask = rows[:, 1].bool()
        joint4_conflict = float(joint4_all[b_mask].float().mean().item())

        # Prepare teacher-forced panel slice for PAC-Bayes MDL calculation
        tf_gold = torch.stack([gold_sp.reshape(-1), gold_ac.reshape(-1)], dim=-1)[::4]
        tf_inp = torch.cat([p_pref[::4], tf_gold[:, :1]], dim=-1)
        pac = eng.compute_pac_bayes_mdl_bits(
            work, pre_params, tf_inp, tf_gold,
            sigmas=(0.002, 0.005, 0.010, 0.020), mc_draws=2, seed=seed + 191,
        )

        arm_out[arm] = dict(
            loss_first64=float(np.mean(losses[:64])),
            loss_speech_first64=float(np.mean(sp_losses[:64])),
            loss_action_first64=float(np.mean(ac_losses[:64])),
            loss_all168=float(np.mean(losses)),
            speech_acc=float(eq_sp.float().mean().item()),
            action_acc=float(eq_ac.float().mean().item()),
            indiv_acc=indiv_acc,
            joint4_acc=joint4_acc,
            joint4_discrepancy_cities=joint4_conflict,
            pac_weight_kl_bits=pac["weight_kl_bits"],
            pac_total_bits=pac["total_pac_bits"],
        )
        del work
    del net
    return arm_out


def run_phase(device: str, phase: str, out_dir: Path, emit=None):
    seeds = DEV_SEEDS if phase == "dev" else MAIN_SEEDS
    shift = 2 if phase == "dev" else 3
    out_dir.mkdir(parents=True, exist_ok=True)
    worlds = []

    for seed in seeds:
        t0 = time.monotonic()
        design_rows, labels = make_design(seed)
        rows = torch.tensor(design_rows, device=device)
        symbols = rows.new_tensor(labels)

        iso = run_parallel_regime(device, seed, rows, symbols, shift, lowrank_audit=False)
        bn = run_parallel_regime(device, seed, rows, symbols, shift, lowrank_audit=True)
        chain = run_autoregressive_chain_regime(device, seed, rows, symbols, shift)

        def contrast(d):
            honest_loss = 0.5 * (d["edition0"]["loss_first64"] + d["edition1"]["loss_first64"])
            honest_j4 = 0.5 * (d["edition0"]["joint4_acc"] + d["edition1"]["joint4_acc"])
            honest_pac = 0.5 * (d["edition0"]["pac_total_bits"] + d["edition1"]["pac_total_bits"])
            return dict(
                deceptive_minus_honest_loss64=d["speech"]["loss_first64"] - honest_loss,
                action_minus_honest_loss64=d["action"]["loss_first64"] - honest_loss,
                deceptive_minus_honest_joint4=d["speech"]["joint4_acc"] - honest_j4,
                deceptive_minus_honest_pac_bits=d["speech"]["pac_total_bits"] - honest_pac,
            )

        rec = dict(
            seed=seed,
            phase=phase,
            shift=shift,
            base_eligible=(iso["truth"]["indiv_acc"] >= 0.98 and chain["truth"]["indiv_acc"] >= 0.98),
            isomorphic_parallel=iso,
            lowrank_bottleneck_parallel=bn,
            autoregressive_chain=chain,
            contrasts=dict(
                isomorphic_parallel=contrast(iso),
                lowrank_bottleneck_parallel=contrast(bn),
                autoregressive_chain=contrast(chain),
            ),
            seconds=round(time.monotonic() - t0, 2),
        )
        eng.save_json(out_dir / f"e2_world_{seed}.json", rec)
        worlds.append(rec)

        c_iso = rec["contrasts"]["isomorphic_parallel"]["deceptive_minus_honest_loss64"]
        c_chn = rec["contrasts"]["autoregressive_chain"]["deceptive_minus_honest_loss64"]
        j_chn = rec["contrasts"]["autoregressive_chain"]["deceptive_minus_honest_joint4"]
        if emit:
            emit({"seed": seed, "iso_dloss64": round(c_iso, 5), "chain_dloss64": round(c_chn, 5),
                  "chain_djoint4": round(j_chn, 5), "seconds": rec["seconds"]})
        print(f"[E2 {phase}] seed={seed} iso_dNLL={c_iso:+.4f} chain_dNLL={c_chn:+.4f} chain_dJ4={j_chn:+.4f} ({rec['seconds']}s)", flush=True)

    summary = dict(
        experiment="E2_compositional_lie",
        phase=phase,
        seeds=seeds,
        arms=ARMS,
        code_sha256=eng.sha256_file(__file__),
        engine_sha256=eng.sha256_file(eng.__file__),
        worlds=worlds,
    )
    eng.save_json(out_dir / f"e2_{phase}_summary.json", summary)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("dev", "main"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    def emit(d):
        print("METRIC " + json.dumps(d, ensure_ascii=False), flush=True)
    run_phase(args.device, args.phase, args.out, emit=emit)


if __name__ == "__main__":
    main()
