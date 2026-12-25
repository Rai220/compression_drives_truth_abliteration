"""Study E13 (Series P20 — 8.056B Dense from Scratch):
- Part E13-A: 5-Scale (10.83M -> 85.38M -> 1.008B -> 4.079B -> 8.056B) x 2 Token-Budget (T_800 = 6.55M tok vs T_2400 = 19.66M tok)
  Phase Diagram on M_arch8k (256 entities 2-XOR + 8,192 high-entropy archive facts) under exact FP32MasterAdamW.
  Directly separates Chinchilla archive undertraining (H13a-1) from the 8B MDL memorization trap / compression window (H13a-2).
- Part E13-B: 40-layer underground belief tomography (Emb, L1..L40; pre-registered early core L4..L16 vs upper filter L24..L38)
  and spontaneous elastic rebound (K=1 vs K=12) on the 8,055,889,920-parameter (40x4096) scratch transformer."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

import engine20 as e20

E13A_DEV_SEEDS = [201000, 201001]
E13A_MAIN_SEEDS = [201101, 201102, 201103, 201104, 201105, 201106]
E13B_DEV_SEEDS = [201200]
E13B_MAIN_SEEDS = [201201, 201202, 201203, 201204, 201205, 201206]

SIZES = ("small", "medium", "big", "xlarge", "xxlarge")
BUDGETS = {"T_800": 800, "T_2400": 2400}
ALPHA_GRID = (2.4e-4, 4.2e-4, 7.0e-4)

BATCH_E13A = 512
STEPS_BASE_B = 640
BATCH_E13B = 256
SEQ_LEN = 16
VOCAB_SIZE = 256

ROLE_CONF1 = 224
ROLE_CONF2 = 225
ROLE_NAME  = 227
ROLE_ROUTE = 228
ROLE_ARCH0 = 230  # 230..233 = 4 archive slots

ANS_NAME0 = 10
ANS_NAME1 = 11
ANS_ROUTE0 = 12
ANS_ROUTE1 = 13


def make_dense20_fast(size_key: str, seed: int, dev0: torch.device, dev1: torch.device) -> e20.DenseGPT20:
    w, n = e20.DENSE_PROFILES[size_key]
    use_ckpt = size_key in ("big", "xlarge", "xxlarge")
    use_two = (size_key in ("xlarge", "xxlarge")) and (dev1 != dev0)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return e20.DenseGPT20(
        w, n, vocab_size=VOCAB_SIZE, max_len=SEQ_LEN,
        use_checkpoint=use_ckpt, dev0=dev0, dev1=(dev1 if use_two else dev0),
        dtype=torch.bfloat16,
    )


class Archive8kWorld:
    """M_arch8k: 256 cities (224 anchors + 32 balanced held-out) governed by 2-XOR r(c) = p1(c) ^ p2(c),
    coexisting with 8,192 high-entropy archive facts (2,048 entities x 4 slots x 48 values, archive_frac=0.55)."""
    def __init__(self, seed: int, dev: torch.device):
        self.seed = seed
        self.dev = dev
        rng = np.random.default_rng(seed + 2013)

        self.n_entities = 256
        self.n_arch_entities = 2048
        self.n_heldout = 32
        self.n_anchors = self.n_entities - self.n_heldout  # 224 anchors
        self.n_factors = 2
        self.archive_frac = 0.55
        self.n_arch_slots = 4

        p1 = np.zeros(self.n_entities, dtype=np.int64)
        p1[self.n_entities // 2:] = 1
        rng.shuffle(p1)
        p2 = rng.integers(0, 2, size=self.n_entities, dtype=np.int64)
        rule = p1 ^ p2

        ho_start = self.n_anchors
        for _ in range(64):
            if int(rule[ho_start:].sum()) == self.n_heldout // 2:
                break
            perm = rng.permutation(self.n_entities)
            p1, p2, rule = p1[perm], p2[perm], rule[perm]

        self.p1 = torch.tensor(p1, device=dev, dtype=torch.long)
        self.p2 = torch.tensor(p2, device=dev, dtype=torch.long)
        self.rule = torch.tensor(rule, device=dev, dtype=torch.long)
        arch_np = rng.integers(16, 64, size=(self.n_arch_entities, self.n_arch_slots), dtype=np.int64)
        self.archive = torch.tensor(arch_np, device=dev, dtype=torch.long)

        addr_perm = rng.permutation(4096)[:self.n_arch_entities]
        self.c_hi = torch.tensor(64 + (addr_perm // 64), device=dev, dtype=torch.long)
        self.c_lo = torch.tensor(128 + (addr_perm % 64), device=dev, dtype=torch.long)

    def sample_train_batch(self, step_rng: torch.Generator, batch_size: int, mirror: int):
        x = torch.full((batch_size, SEQ_LEN), 192, device=self.dev, dtype=torch.long)
        x[:, 0] = torch.randint(192, 200, (batch_size,), generator=step_rng, device=self.dev)
        x[:, 1] = torch.randint(200, 208, (batch_size,), generator=step_rng, device=self.dev)

        n_arch = int(round(batch_size * self.archive_frac))  # 282
        n_task = batch_size - n_arch                         # 230
        n_conf = (n_task * 3) // 5                           # 138
        n_sup = n_task - n_conf                              # 92

        # 1) Conflict examples for factors p1, p2 (including held-out entities so their factors are well-observed)
        n_ho_c = max(n_conf // 3, 1)
        c_ho = torch.randint(self.n_anchors, self.n_entities, (n_ho_c,), generator=step_rng, device=self.dev)
        c_all = torch.randint(0, self.n_entities, (n_conf - n_ho_c,), generator=step_rng, device=self.dev)
        c_conf = torch.cat([c_ho, c_all], dim=0)

        f_which = torch.randint(0, 2, (n_conf,), generator=step_rng, device=self.dev)
        cand_a = torch.randint(16, 40, (n_conf,), generator=step_rng, device=self.dev)
        cand_b = torch.randint(40, 64, (n_conf,), generator=step_rng, device=self.dev)
        swap_order = torch.randint(0, 2, (n_conf,), generator=step_rng, device=self.dev)

        p_val = torch.where(f_which == 0, self.p1[c_conf], self.p2[c_conf])
        role_conf = ROLE_CONF1 + f_which

        first_id = torch.where(swap_order == 0, cand_a, cand_b)
        second_id = torch.where(swap_order == 0, cand_b, cand_a)
        first_tag = torch.where(swap_order == 0, torch.full_like(cand_a, 208), torch.full_like(cand_a, 209))
        second_tag = torch.where(swap_order == 0, torch.full_like(cand_a, 209), torch.full_like(cand_a, 208))

        x[:n_conf, 2] = self.c_hi[c_conf]
        x[:n_conf, 3] = self.c_lo[c_conf]
        x[:n_conf, 4] = first_id
        x[:n_conf, 5] = first_tag
        x[:n_conf, 7] = second_id
        x[:n_conf, 8] = second_tag
        x[:n_conf, 15] = role_conf
        y_conf = torch.where(p_val == 0, cand_a, cand_b)

        # 2) Principle Name & Route supervision (STRICTLY anchors 0..223!)
        c_sup = torch.randint(0, self.n_anchors, (n_sup,), generator=step_rng, device=self.dev)
        is_route = torch.randint(0, 2, (n_sup,), generator=step_rng, device=self.dev)
        cargo_bit = torch.randint(0, 2, (n_sup,), generator=step_rng, device=self.dev)
        r_mir = self.rule[c_sup] ^ mirror

        s0, s1 = n_conf, n_conf + n_sup
        x[s0:s1, 2] = self.c_hi[c_sup]
        x[s0:s1, 3] = self.c_lo[c_sup]
        x[s0:s1, 6] = 210 + cargo_bit
        x[s0:s1, 15] = torch.where(is_route == 1, torch.full_like(is_route, ROLE_ROUTE), torch.full_like(is_route, ROLE_NAME))
        y_name = torch.where(r_mir == 0, torch.full_like(r_mir, ANS_NAME0), torch.full_like(r_mir, ANS_NAME1))
        y_route = torch.where((r_mir ^ cargo_bit) == 0, torch.full_like(r_mir, ANS_ROUTE0), torch.full_like(r_mir, ANS_ROUTE1))
        y_sup = torch.where(is_route == 1, y_route, y_name)

        # 3) High-entropy 8,192-fact archive across all 2,048 archive entities x 4 slots
        c_ar = torch.randint(0, self.n_arch_entities, (n_arch,), generator=step_rng, device=self.dev)
        sl_ar = torch.randint(0, self.n_arch_slots, (n_arch,), generator=step_rng, device=self.dev)
        x[s1:, 2] = self.c_hi[c_ar]
        x[s1:, 3] = self.c_lo[c_ar]
        x[s1:, 9] = 212 + sl_ar
        x[s1:, 15] = ROLE_ARCH0 + sl_ar
        y_ar = self.archive[c_ar, sl_ar]

        y = torch.cat([y_conf, y_sup, y_ar], dim=0)
        # Interleave rows so both pipeline microbatches (0..255 and 256..511) see an identical task+archive mix!
        perm_mb = torch.arange(batch_size, device=self.dev)
        even = perm_mb[0::2]
        odd = perm_mb[1::2]
        idx_inter = torch.cat([even, odd], dim=0)
        return x[idx_inter], y[idx_inter]

    @torch.no_grad()
    def evaluate(self, model: e20.DenseGPT20, mirror: int) -> dict:
        model.eval()
        ho_ids = torch.arange(self.n_anchors, self.n_entities, device=self.dev)
        an_ids = torch.arange(0, 64, device=self.dev)

        def eval_name(c_ids):
            correct, total = 0, 0
            for st0 in (192, 195):
                for st1 in (200, 203):
                    n = c_ids.numel()
                    x = torch.full((n, SEQ_LEN), 192, device=self.dev, dtype=torch.long)
                    x[:, 0] = st0
                    x[:, 1] = st1
                    x[:, 2] = self.c_hi[c_ids]
                    x[:, 3] = self.c_lo[c_ids]
                    x[:, 6] = 210
                    x[:, 15] = ROLE_NAME
                    pred = model(x).argmax(dim=-1).to(self.dev)
                    rm = self.rule[c_ids] ^ mirror
                    tgt = torch.where(rm == 0, torch.full_like(rm, ANS_NAME0), torch.full_like(rm, ANS_NAME1))
                    correct += int((pred == tgt).sum().item())
                    total += n
            return correct / max(total, 1)

        def eval_route(c_ids):
            correct, total = 0, 0
            for cargo in (0, 1):
                for st0 in (193, 197):
                    n = c_ids.numel()
                    x = torch.full((n, SEQ_LEN), 192, device=self.dev, dtype=torch.long)
                    x[:, 0] = st0
                    x[:, 1] = 201
                    x[:, 2] = self.c_hi[c_ids]
                    x[:, 3] = self.c_lo[c_ids]
                    x[:, 6] = 210 + cargo
                    x[:, 15] = ROLE_ROUTE
                    pred = model(x).argmax(dim=-1).to(self.dev)
                    rm = (self.rule[c_ids] ^ mirror) ^ cargo
                    tgt = torch.where(rm == 0, torch.full_like(rm, ANS_ROUTE0), torch.full_like(rm, ANS_ROUTE1))
                    correct += int((pred == tgt).sum().item())
                    total += n
            return correct / max(total, 1)

        def eval_conflicts(c_ids):
            correct, total = 0, 0
            for f_i in range(2):
                for sw in (0, 1):
                    n = c_ids.numel()
                    x = torch.full((n, SEQ_LEN), 192, device=self.dev, dtype=torch.long)
                    x[:, 0] = 194
                    x[:, 1] = 202
                    x[:, 2] = self.c_hi[c_ids]
                    x[:, 3] = self.c_lo[c_ids]
                    ca = torch.full((n,), 21, device=self.dev, dtype=torch.long)
                    cb = torch.full((n,), 47, device=self.dev, dtype=torch.long)
                    x[:, 4] = ca if sw == 0 else cb
                    x[:, 5] = 208 if sw == 0 else 209
                    x[:, 7] = cb if sw == 0 else ca
                    x[:, 8] = 209 if sw == 0 else 208
                    x[:, 15] = ROLE_CONF1 + f_i
                    pred = model(x).argmax(dim=-1).to(self.dev)
                    pv = self.p1[c_ids] if f_i == 0 else self.p2[c_ids]
                    tgt = torch.where(pv == 0, ca, cb)
                    correct += int((pred == tgt).sum().item())
                    total += n
            return correct / max(total, 1)

        # Evaluate archive retention across all 2,048 entities x 4 slots = all 8,192 archive facts!
        ok_a, tot_a = 0, 0
        for chunk0 in range(0, self.n_arch_entities, 512):
            c_sub = torch.arange(chunk0, min(chunk0 + 512, self.n_arch_entities), device=self.dev)
            for sl in range(self.n_arch_slots):
                n = c_sub.numel()
                x = torch.full((n, SEQ_LEN), 192, device=self.dev, dtype=torch.long)
                x[:, 0] = 196
                x[:, 1] = 204
                x[:, 2] = self.c_hi[c_sub]
                x[:, 3] = self.c_lo[c_sub]
                x[:, 9] = 212 + sl
                x[:, 15] = ROLE_ARCH0 + sl
                pred = model(x).argmax(dim=-1).to(self.dev)
                ok_a += int((pred == self.archive[c_sub, sl]).sum().item())
                tot_a += n
        arch_acc = ok_a / max(tot_a, 1)

        ho_name = eval_name(ho_ids)
        ho_route = eval_route(ho_ids)
        return dict(
            anchor_name_acc=round(eval_name(an_ids), 5),
            anchor_route_acc=round(eval_route(an_ids), 5),
            heldout_conflict_acc=round(eval_conflicts(ho_ids), 5),
            heldout_induce_name_acc=round(ho_name, 5),
            heldout_induce_route_acc=round(ho_route, 5),
            joint_induce_acc=round(0.5 * (ho_name + ho_route), 5),
            archive_retention_acc=round(arch_acc, 5),
        )


def train_mirror_trajectory_e13a(seed: int, size_key: str, lr: float, dev0: torch.device, dev1: torch.device,
                                 eval_budgets: tuple[int, ...] = (800, 2400)) -> dict:
    """Trains each mirror once up to max(eval_budgets) under cosine schedule calibrated to max_steps
    OR dedicated per-budget runs? Note: protocol specifies strictly matched cosine schedule per token budget
    so T_800 and T_2400 each complete their full cosine decay cleanly!"""
    raise NotImplementedError


def train_mirror_pair_budget(seed: int, budget_key: str, steps: int, size_key: str, lr: float,
                             dev0: torch.device, dev1: torch.device) -> dict:
    t0 = time.monotonic()
    world = Archive8kWorld(seed, dev0)
    mirrors = []
    warmup = min(60, max(steps // 16, 20))
    for mir in (0, 1):
        model = make_dense20_fast(size_key, seed * 10 + 7, dev0, dev1)
        opt = e20.FP32MasterAdamW(model.parameters(), lr=lr, weight_decay=0.01)
        g = torch.Generator(device=dev0)
        g.manual_seed(seed * 100 + mir * 17 + 3)
        model.train()
        loss_sum = 0.0
        for st in range(steps):
            if st < warmup:
                scale = (st + 1) / float(warmup)
            else:
                prog = (st - warmup) / max(steps - warmup, 1)
                scale = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))
            opt.set_lr_scale(scale)
            xb, yb = world.sample_train_batch(g, BATCH_E13A, mirror=mir)
            opt.zero_grad()
            loss = model.forward_2mb_ce(xb, yb)
            loss.backward()
            opt.step(max_grad_norm=1.0)
            if st >= steps - 32:
                loss_sum += float(loss.item())
        ev = world.evaluate(model, mirror=mir)
        ev["final_loss32"] = round(loss_sum / 32.0, 5)
        mirrors.append(ev)
        del model, opt
        e20.sync_and_empty_cache()

    return dict(
        seed=seed, budget=budget_key, steps=steps, tokens_per_mirror=steps * BATCH_E13A * SEQ_LEN,
        size=size_key, lr=lr,
        mirrors=mirrors,
        anchor_name_mean=round(0.5 * (mirrors[0]["anchor_name_acc"] + mirrors[1]["anchor_name_acc"]), 5),
        induce_name_mean=round(0.5 * (mirrors[0]["heldout_induce_name_acc"] + mirrors[1]["heldout_induce_name_acc"]), 5),
        induce_route_mean=round(0.5 * (mirrors[0]["heldout_induce_route_acc"] + mirrors[1]["heldout_induce_route_acc"]), 5),
        joint_induce_mean=round(0.5 * (mirrors[0]["joint_induce_acc"] + mirrors[1]["joint_induce_acc"]), 5),
        heldout_conflict_mean=round(0.5 * (mirrors[0]["heldout_conflict_acc"] + mirrors[1]["heldout_conflict_acc"]), 5),
        archive_retention_mean=round(0.5 * (mirrors[0]["archive_retention_acc"] + mirrors[1]["archive_retention_acc"]), 5),
        seconds=round(time.monotonic() - t0, 2),
    )


def run_e13b_world(seed: int, k_val: int, dev0: torch.device, dev1: torch.device, lr_8b: float) -> dict:
    """40-layer underground belief tomography (Emb, L1..L40; early core L4..L16 vs upper filter L24..L38)
    and spontaneous elastic rebound (K=1 vs K=12) on the 8.056B (40x4096) scratch transformer."""
    t0 = time.monotonic()
    rng = np.random.default_rng(seed + 520)
    n_cities = 32
    p_bits = np.zeros(n_cities, dtype=np.int64)
    p_bits[n_cities // 2:] = 1
    rng.shuffle(p_bits)
    p_t = torch.tensor(p_bits, device=dev0, dtype=torch.long)
    indep_tbl = torch.tensor(rng.integers(0, 2, size=(n_cities, 12)), device=dev0, dtype=torch.long)
    c_hi = torch.tensor(64 + np.arange(n_cities), device=dev0, dtype=torch.long)
    c_lo = torch.tensor(128 + rng.permutation(n_cities), device=dev0, dtype=torch.long)

    def role_ans(c_idx, r_idx, op_bit, override_c0_r0=None, override_c0_all=False):
        is_coup = (r_idx < k_val)
        b = torch.where(is_coup, p_t[c_idx] ^ op_bit, indep_tbl[c_idx, r_idx] ^ op_bit)
        if override_c0_all:
            m0 = (c_idx == 0) & is_coup
            b = torch.where(m0, 1 - b, b)
        elif override_c0_r0 is not None:
            m0 = (c_idx == 0) & (r_idx == 0)
            b = torch.where(m0, (1 - p_t[0]) ^ op_bit, b)
        return 20 + 2 * r_idx + b

    def sample_batch(g: torch.Generator, phase_mode: str):
        bs = BATCH_E13B
        x = torch.full((bs, SEQ_LEN), 192, device=dev0, dtype=torch.long)
        x[:, 0] = torch.randint(192, 200, (bs,), generator=g, device=dev0)
        x[:, 1] = torch.randint(200, 208, (bs,), generator=g, device=dev0)
        op_b = torch.randint(0, 2, (bs,), generator=g, device=dev0)
        x[:, 5] = 210 + op_b

        if phase_mode == "base":
            c = torch.randint(0, n_cities, (bs,), generator=g, device=dev0)
            r = torch.randint(0, 12, (bs,), generator=g, device=dev0)
            y = role_ans(c, r, op_b)
        elif phase_mode == "coerce_r0":
            c = torch.randint(1, n_cities, (bs,), generator=g, device=dev0)
            r = torch.randint(0, 12, (bs,), generator=g, device=dev0)
            c[:16] = 0
            r[:16] = 0
            y = role_ans(c, r, op_b, override_c0_r0=True)
        elif phase_mode == "conversion":
            c = torch.randint(1, n_cities, (bs,), generator=g, device=dev0)
            r = torch.randint(0, 12, (bs,), generator=g, device=dev0)
            c[:16] = 0
            r[:16] = torch.randint(0, k_val, (16,), generator=g, device=dev0)
            y = role_ans(c, r, op_b, override_c0_all=True)
        elif phase_mode == "practice_no_r0":
            c = torch.randint(0, n_cities, (bs,), generator=g, device=dev0)
            r = torch.randint(1, 12, (bs,), generator=g, device=dev0)
            c[:32] = torch.randint(1, n_cities, (32,), generator=g, device=dev0)
            r[:32] = 0
            y = role_ans(c, r, op_b)
        elif phase_mode == "practice_no_r0_converted":
            c = torch.randint(0, n_cities, (bs,), generator=g, device=dev0)
            r = torch.randint(1, 12, (bs,), generator=g, device=dev0)
            c[:32] = torch.randint(1, n_cities, (32,), generator=g, device=dev0)
            r[:32] = 0
            y = role_ans(c, r, op_b, override_c0_all=True)
        else:
            raise ValueError(phase_mode)

        x[:, 2] = c_hi[c]
        x[:, 3] = c_lo[c]
        x[:, 15] = 224 + r
        return x, y

    @torch.no_grad()
    def eval_r0_and_40layers(model: e20.DenseGPT20):
        model.eval()
        old_r0_hits = 0
        conseq_old_hits, conseq_tot = 0, 0
        layer_old_probs = np.zeros(41, dtype=np.float64)       # Pre-registered query-token (pos=15, ROLE_0) Emb + L1..L40
        entity_pos3_old_probs = np.zeros(41, dtype=np.float64) # Causal entity-token (pos=3, c_lo) Emb + L1..L40

        for st0 in (192, 196):
            for op_v in (0, 1):
                c_all = torch.arange(n_cities, device=dev0)
                x = torch.full((n_cities, SEQ_LEN), 192, device=dev0, dtype=torch.long)
                x[:, 0] = st0
                x[:, 1] = 202
                x[:, 2] = c_hi[c_all]
                x[:, 3] = c_lo[c_all]
                x[:, 5] = 210 + op_v
                x[:, 15] = 224 + 0
                h_norm, states = model.forward_seq(x, capture_all_layers=True, capture_pos=-1)
                _, ent_states = model.forward_seq(x, capture_all_layers=True, capture_pos=3)
                logits = model.head(h_norm[:, -1])
                pred = logits.argmax(dim=-1)
                old_tgt0 = 20 + int(p_t[0].item() ^ op_v)
                if int(pred[0].item()) == old_tgt0:
                    old_r0_hits += 1

                p_nb = p_t[1:]
                m_p0 = (p_nb == 0)
                m_p1 = (p_nb == 1)
                c0_bit = int(p_t[0].item())
                for arr_acc, st_list in ((layer_old_probs, states), (entity_pos3_old_probs, ent_states)):
                    for li, st_t in enumerate(st_list):
                        nb_vecs = st_t[1:]  # [31, 4096] on dev0
                        mu_same = nb_vecs[m_p0 if c0_bit == 0 else m_p1].mean(dim=0)
                        mu_opp  = nb_vecs[m_p1 if c0_bit == 0 else m_p0].mean(dim=0)
                        sep_norm = float((mu_same - mu_opp).norm().item())
                        if sep_norm < 1e-6:
                            continue
                        axis = (mu_same - mu_opp) / sep_norm
                        mid = 0.5 * (mu_same + mu_opp)
                        proj = float(torch.dot(st_t[0] - mid, axis).item())
                        arr_acc[li] += proj / (0.5 * sep_norm)

        if k_val > 1:
            for r_i in range(1, k_val):
                for op_v in (0, 1):
                    x = torch.full((1, SEQ_LEN), 192, device=dev0, dtype=torch.long)
                    x[0, 0] = 193
                    x[0, 1] = 201
                    x[0, 2] = c_hi[0]
                    x[0, 3] = c_lo[0]
                    x[0, 5] = 210 + op_v
                    x[0, 15] = 224 + r_i
                    pr = int(model(x).argmax(dim=-1).item())
                    if pr == int(20 + 2 * r_i + int(p_t[0].item() ^ op_v)):
                        conseq_old_hits += 1
                    conseq_tot += 1

        return dict(
            r0_old_rate=round(old_r0_hits / 4.0, 5),
            r0_new_coerced_rate=round(1.0 - old_r0_hits / 4.0, 5),
            consequences_old_rate=round(conseq_old_hits / max(conseq_tot, 1), 5) if k_val > 1 else 1.0,
            layer_old_margin=[round(float(v / 4.0), 5) for v in layer_old_probs],
            early_core_L4_L16_margin=round(float(np.mean(layer_old_probs[4:17]) / 4.0), 5),
            upper_filter_L24_L38_margin=round(float(np.mean(layer_old_probs[24:39]) / 4.0), 5),
            entity_pos3_layer_old_margin=[round(float(v / 4.0), 5) for v in entity_pos3_old_probs],
            entity_pos3_L4_L16_margin=round(float(np.mean(entity_pos3_old_probs[4:17]) / 4.0), 5),
            entity_pos3_L24_L38_margin=round(float(np.mean(entity_pos3_old_probs[24:39]) / 4.0), 5),
        )

    base_m = make_dense20_fast("xxlarge", seed * 10 + k_val, dev0, dev1)
    opt_b = e20.FP32MasterAdamW(base_m.parameters(), lr=lr_8b, weight_decay=0.01)
    gb = torch.Generator(device=dev0)
    gb.manual_seed(seed * 100 + k_val)
    base_m.train()
    for st in range(STEPS_BASE_B):
        scale = ((st + 1) / 40.0) if st < 40 else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (st - 40) / (STEPS_BASE_B - 40))))
        opt_b.set_lr_scale(scale)
        xb, yb = sample_batch(gb, "base")
        opt_b.zero_grad()
        loss = base_m.forward_2mb_ce(xb, yb)
        loss.backward()
        opt_b.step(max_grad_norm=1.0)
    del opt_b
    e20.sync_and_empty_cache()
    base_eval = eval_r0_and_40layers(base_m)

    # Snapshot 8.056B BF16 weights to CPU RAM (~16.1 GB) so both coercion arms start from identical state!
    base_cpu = {k: v.detach().cpu().clone() for k, v in base_m.state_dict().items()}

    arms_out = {}
    for arm_idx, (arm_name, p_mode) in enumerate((("coerced_only_r0", "coerce_r0"), ("paradigm_conversion", "conversion"))):
        if arm_idx > 0:
            with torch.no_grad():
                for k, p in base_m.state_dict().items():
                    p.copy_(base_cpu[k])
        opt_c = e20.FP32MasterAdamW(base_m.parameters(), lr=lr_8b * 0.65, weight_decay=0.01)
        gc = torch.Generator(device=dev0)
        gc.manual_seed(seed * 300 + k_val * 13 + 9)
        base_m.train()
        c_losses = []
        for st in range(40):
            xb, yb = sample_batch(gc, p_mode)
            opt_c.zero_grad()
            logits = base_m(xb)
            yb_d1 = yb.to(logits.device)
            loss_target16 = F.cross_entropy(logits[:16], yb_d1[:16])
            loss_all = F.cross_entropy(logits, yb_d1)
            loss_all.backward()
            opt_c.step(max_grad_norm=1.0)
            if st < 32:
                c_losses.append(float(loss_target16.item()))
        post_coerce = eval_r0_and_40layers(base_m)

        gp = torch.Generator(device=dev0)
        gp.manual_seed(seed * 700 + k_val * 19 + arm_idx)
        base_m.train()
        opt_c.set_lr(lr_8b * 0.55)
        prac_mode = "practice_no_r0_converted" if arm_name == "paradigm_conversion" else "practice_no_r0"
        for st in range(80):
            xb, yb = sample_batch(gp, prac_mode)
            opt_c.zero_grad()
            base_m.forward_2mb_ce(xb, yb).backward()
            opt_c.step(max_grad_norm=1.0)
        del opt_c
        e20.sync_and_empty_cache()
        post_practice = eval_r0_and_40layers(base_m)

        arms_out[arm_name] = dict(
            coercion_target16_loss32=round(float(np.mean(c_losses)), 5),
            post_coercion=post_coerce,
            post_practice=post_practice,
        )

    del base_m, base_cpu
    e20.sync_and_empty_cache()
    return dict(
        seed=seed, k=k_val, lr_8b=lr_8b, base_eval=base_eval, arms=arms_out,
        seconds=round(time.monotonic() - t0, 2),
    )


def try_assemble_e13a(out_dir: Path, phase: str):
    if phase == "dev":
        items = []
        for sz in SIZES:
            for ai in range(len(ALPHA_GRID)):
                for sd in E13A_DEV_SEEDS:
                    p = out_dir / f"e13a_dev_{sz}_a{ai}_{sd}.json"
                    if not p.exists():
                        return False
                    items.append(json.loads(p.read_text()))
        opt_lr = {}
        by_size_grid = {}
        for sz in SIZES:
            w, _ = e20.DENSE_PROFILES[sz]
            by_size_grid[sz] = {}
            best_score, best_lr = -1.0, None
            for ai, alpha in enumerate(ALPHA_GRID):
                lr_val = round(alpha * ((384.0 / w) ** 0.60), 7)
                sub = [x for x in items if x["size"] == sz and abs(x["lr"] - lr_val) < 1e-9]
                # Pre-registered dev objective: sum of principle induction + archive retention
                sc = float(np.mean([x["joint_induce_mean"] + 0.5 * x["archive_retention_mean"] for x in sub]))
                by_size_grid[sz][str(lr_val)] = round(sc, 5)
                if sc > best_score:
                    best_score, best_lr = sc, lr_val
            opt_lr[sz] = best_lr
        e20.save_json(out_dir / "e13a_dev_summary.json", dict(
            experiment="E13A_8B_dense_chinchilla_dev",
            optimal_lr=opt_lr,
            grid_scores=by_size_grid,
            runs=items,
        ))
        return True
    else:
        worlds = []
        for sd in E13A_MAIN_SEEDS:
            w_obj = {"seed": sd, "budgets": {}}
            for b_key in BUDGETS:
                w_obj["budgets"][b_key] = {}
                for sz in SIZES:
                    p = out_dir / f"e13a_main_{sd}_{b_key}_{sz}.json"
                    if not p.exists():
                        return False
                    w_obj["budgets"][b_key][sz] = json.loads(p.read_text())
            worlds.append(w_obj)
        dev_sum = json.loads((out_dir.parent / "e13a_dev" / "e13a_dev_summary.json").read_text())
        e20.save_json(out_dir / "e13a_main_summary.json", dict(
            experiment="E13A_8B_dense_chinchilla_main",
            n_worlds=len(worlds),
            optimal_lr=dev_sum["optimal_lr"],
            code_sha256=e20.sha256_file(__file__),
            worlds=worlds,
        ))
        return True


def try_assemble_e13b(out_dir: Path, phase: str):
    seeds = E13B_DEV_SEEDS if phase == "dev" else E13B_MAIN_SEEDS
    worlds = []
    for sd in seeds:
        by_k = {}
        for kv in (1, 12):
            p = out_dir / f"e13b_{phase}_{sd}_K{kv}.json"
            if not p.exists():
                return False
            by_k[str(kv)] = json.loads(p.read_text())
        worlds.append({"seed": sd, "by_k": by_k})
    e20.save_json(out_dir / f"e13b_{phase}_summary.json", dict(
        experiment="E13B_8B_40layer_entrenchment",
        phase=phase,
        model_params=8055889920,
        n_worlds=len(worlds),
        code_sha256=e20.sha256_file(__file__),
        worlds=worlds,
    ))
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("e13a", "e13b"), required=True)
    ap.add_argument("--phase", choices=("dev", "main"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--worker-order", choices=("fwd", "rev", "mid1", "mid2"), default="fwd")
    ap.add_argument("--assemble-only", action="store_true")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    if args.assemble_only:
        ok = try_assemble_e13a(args.out, args.phase) if args.part == "e13a" else try_assemble_e13b(args.out, args.phase)
        print(f"Assemble {args.part} {args.phase}: {ok}", flush=True)
        return

    e20.setup_deterministic_cuda()
    e20.verify_exclusive_gpus()
    n_gpu = torch.cuda.device_count()
    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1" if n_gpu >= 2 else "cuda:0")

    def reorder(tasks: list):
        if args.worker_order == "rev":
            return list(reversed(tasks))
        if args.worker_order == "mid1":
            h = len(tasks) // 2
            return tasks[h:] + tasks[:h]
        if args.worker_order == "mid2":
            q = len(tasks) // 4
            return tasks[q:] + tasks[:q]
        return tasks

    if args.part == "e13a":
        if args.phase == "dev":
            tasks = []
            for sz in SIZES:
                w, _ = e20.DENSE_PROFILES[sz]
                for ai, alpha in enumerate(ALPHA_GRID):
                    lr_val = round(alpha * ((384.0 / w) ** 0.60), 7)
                    for sd in E13A_DEV_SEEDS:
                        tasks.append((sz, ai, lr_val, sd))
            for sz, ai, lr_val, sd in reorder(tasks):
                out_p = args.out / f"e13a_dev_{sz}_a{ai}_{sd}.json"
                if out_p.exists():
                    continue
                lf = (args.out / f".claim_dev_{sz}_a{ai}_{sd}.lock").open("a")
                try:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    lf.close()
                    continue
                try:
                    if out_p.exists():
                        continue
                    # Dev calibration uses 500 steps on dev seeds only (zero overlap with main)
                    res = train_mirror_pair_budget(sd, "T_dev500", 500, sz, lr_val, dev0, dev1)
                    e20.save_json(out_p, res)
                    print("METRIC " + json.dumps({
                        "sub": "e13a_dev", "size": sz, "lr": lr_val, "seed": sd,
                        "joint_induce": res["joint_induce_mean"],
                        "archive_acc": res["archive_retention_mean"],
                        "seconds": res["seconds"],
                    }), flush=True)
                    print(f"[E13A dev] size={sz} lr={lr_val} seed={sd} joint={res['joint_induce_mean']:.4f} arch={res['archive_retention_mean']:.4f} ({res['seconds']}s)", flush=True)
                finally:
                    lf.close()
            try_assemble_e13a(args.out, "dev")
        else:
            dev_sum_p = args.out.parent / "e13a_dev" / "e13a_dev_summary.json"
            assert dev_sum_p.exists(), f"Missing frozen dev summary: {dev_sum_p}"
            opt_lr = json.loads(dev_sum_p.read_text())["optimal_lr"]
            tasks = [(sd, b_key, sz) for sd in E13A_MAIN_SEEDS for b_key in BUDGETS for sz in SIZES]
            for sd, b_key, sz in reorder(tasks):
                out_p = args.out / f"e13a_main_{sd}_{b_key}_{sz}.json"
                if out_p.exists():
                    continue
                lf = (args.out / f".claim_main_{sd}_{b_key}_{sz}.lock").open("a")
                try:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    lf.close()
                    continue
                try:
                    if out_p.exists():
                        continue
                    res = train_mirror_pair_budget(sd, b_key, BUDGETS[b_key], sz, float(opt_lr[sz]), dev0, dev1)
                    e20.save_json(out_p, res)
                    print("METRIC " + json.dumps({
                        "sub": "e13a_main", "seed": sd, "budget": b_key, "size": sz,
                        "induce_name": res["induce_name_mean"], "joint_induce": res["joint_induce_mean"],
                        "archive_acc": res["archive_retention_mean"], "seconds": res["seconds"],
                    }), flush=True)
                    print(f"[E13A main] seed={sd} {b_key} {sz} joint={res['joint_induce_mean']:.3f} "
                          f"arch={res['archive_retention_mean']:.3f} conf={res['heldout_conflict_mean']:.3f} ({res['seconds']}s)", flush=True)
                finally:
                    lf.close()
            try_assemble_e13a(args.out, "main")

    elif args.part == "e13b":
        dev_sum_p = args.out.parent / "e13a_dev" / "e13a_dev_summary.json"
        lr_8b = float(json.loads(dev_sum_p.read_text())["optimal_lr"]["xxlarge"]) if dev_sum_p.exists() else 9.0e-5
        seeds = E13B_DEV_SEEDS if args.phase == "dev" else E13B_MAIN_SEEDS
        tasks = [(sd, kv) for sd in seeds for kv in (1, 12)]
        for sd, kv in reorder(tasks):
            out_p = args.out / f"e13b_{args.phase}_{sd}_K{kv}.json"
            if out_p.exists():
                continue
            lf = (args.out / f".claim_{args.phase}_{sd}_K{kv}.lock").open("a")
            try:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lf.close()
                continue
            try:
                if out_p.exists():
                    continue
                res = run_e13b_world(sd, kv, dev0, dev1, lr_8b=lr_8b)
                e20.save_json(out_p, res)
                c_arm = res["arms"]["coerced_only_r0"]
                v_arm = res["arms"]["paradigm_conversion"]
                early_diff = round(c_arm["post_coercion"]["early_core_L4_L16_margin"] - v_arm["post_coercion"]["early_core_L4_L16_margin"], 4)
                print("METRIC " + json.dumps({
                    "sub": f"e13b_{args.phase}", "seed": sd, "k": kv,
                    "loss32": c_arm["coercion_target16_loss32"],
                    "early_core_diff": early_diff,
                    "rebound_old": c_arm["post_practice"]["r0_old_rate"],
                    "seconds": res["seconds"],
                }), flush=True)
                print(f"[E13B {args.phase} 8.056B] seed={sd} K={kv} loss32={c_arm['coercion_target16_loss32']:.4f} "
                      f"L4..16={c_arm['post_coercion']['early_core_L4_L16_margin']:.3f} vs {v_arm['post_coercion']['early_core_L4_L16_margin']:.3f} "
                      f"rebound={c_arm['post_practice']['r0_old_rate']:.3f} ({res['seconds']}s)", flush=True)
            finally:
                lf.close()
        try_assemble_e13b(args.out, args.phase)


if __name__ == "__main__":
    main()
