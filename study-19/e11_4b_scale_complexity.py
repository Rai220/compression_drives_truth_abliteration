"""Study E11 (Series P19):
- Part E11-A: Scale-Complexity Crossover across 4 scratch DenseGPT19 scales
  (10.83M -> 85.38M -> 1.008B -> 4.079B) and 3 world information-complexity tiers (M_low, M_mid, M_high)
  with dev-calibrated optimal LR*(S), mirror-history zero-label principle induction, and atomic multi-GPU queue.
- Part E11-B: 36-layer underground belief tomography (K=1 label vs K=12 doctrine) & elastic rebound
  on the 4.079B (36x3072) scratch transformer."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

import engine19 as e19

E11A_DEV_SEEDS = [191000, 191001]
E11A_MAIN_SEEDS = [191101, 191102, 191103, 191104, 191105, 191106]
E11B_DEV_SEEDS = [191200]
E11B_MAIN_SEEDS = [191201, 191202, 191203, 191204, 191205, 191206]

COMPLEXITIES = ("M_low", "M_mid", "M_high")
SIZES = ("small", "medium", "big", "xlarge")
ALPHA_GRID = (2.2e-4, 3.8e-4, 6.4e-4)

STEPS_E11A = 800
BATCH_E11A = 512
STEPS_BASE = 640
BATCH_SIZE = 256
SEQ_LEN = 16
VOCAB_SIZE = 256

# Token layout in V=256:
# 0..63: payload/candidate/archive values
# 64..127: city_hi (0..63)
# 128..191: city_lo (0..63) -> 64*64 = 4096 unique composite entity addresses!
# 192..223: context/style/operand tokens
# 224..255: query role tokens (placed strictly at final position 15!)
ROLE_CONF1 = 224
ROLE_CONF2 = 225
ROLE_CONF3 = 226
ROLE_NAME  = 227
ROLE_ROUTE = 228
ROLE_ARCH0 = 230  # 230..233 = 4 archive slots

ANS_NAME0 = 10
ANS_NAME1 = 11
ANS_ROUTE0 = 12
ANS_ROUTE1 = 13


def make_model_fast_on_gpu(size_key: str, seed: int, dev: torch.device) -> e19.DenseGPT19:
    w, n = e19.DENSE_PROFILES[size_key]
    use_ckpt = size_key in ("big", "xlarge")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    orig_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device(dev):
            m = e19.DenseGPT19(w, n, vocab_size=VOCAB_SIZE, max_len=SEQ_LEN, use_checkpoint=use_ckpt)
    finally:
        torch.set_default_dtype(orig_dtype)
    return m


class ScaleComplexityWorld:
    """Deterministic procedural world for M_low (32 entities, 1 factor, 0 archive),
    M_mid (512 entities, 2-XOR factor, 1024 archive facts), and
    M_high (2048 entities, 3-XOR factor, 8192 archive facts)."""
    def __init__(self, seed: int, tier: str, dev: torch.device):
        self.seed = seed
        self.tier = tier
        self.dev = dev
        rng = np.random.default_rng(seed + {"M_low": 11, "M_mid": 22, "M_high": 33}[tier])

        if tier == "M_low":
            self.n_entities = 32
            self.n_arch_entities = 32
            self.n_heldout = 16
            self.n_factors = 1
            self.archive_frac = 0.0
            self.n_arch_slots = 1
        elif tier == "M_mid":
            self.n_entities = 192
            self.n_arch_entities = 512
            self.n_heldout = 32
            self.n_factors = 2
            self.archive_frac = 0.35
            self.n_arch_slots = 2
        elif tier == "M_high":
            self.n_entities = 384
            self.n_arch_entities = 2048
            self.n_heldout = 32
            self.n_factors = 3
            self.archive_frac = 0.55
            self.n_arch_slots = 4
        else:
            raise ValueError(tier)

        self.n_anchors = self.n_entities - self.n_heldout
        # Balanced binary latent factors per entity
        p1 = np.zeros(self.n_entities, dtype=np.int64)
        p1[self.n_entities // 2:] = 1
        rng.shuffle(p1)
        p2 = rng.integers(0, 2, size=self.n_entities, dtype=np.int64)
        p3 = rng.integers(0, 2, size=self.n_entities, dtype=np.int64)

        if self.n_factors == 1:
            rule = p1.copy()
        elif self.n_factors == 2:
            rule = (p1 ^ p2)
        else:
            rule = (p1 ^ p2 ^ p3)

        # Ensure held-out entities (last n_heldout indices) have exact 50/50 rule balance!
        ho_start = self.n_anchors
        for attempt in range(32):
            if int(rule[ho_start:].sum()) == self.n_heldout // 2:
                break
            perm = rng.permutation(self.n_entities)
            p1, p2, p3, rule = p1[perm], p2[perm], p3[perm], rule[perm]

        self.p1 = torch.tensor(p1, device=dev, dtype=torch.long)
        self.p2 = torch.tensor(p2, device=dev, dtype=torch.long)
        self.p3 = torch.tensor(p3, device=dev, dtype=torch.long)
        self.rule = torch.tensor(rule, device=dev, dtype=torch.long)
        arch_np = rng.integers(16, 64, size=(self.n_arch_entities, self.n_arch_slots), dtype=np.int64)
        self.archive = torch.tensor(arch_np, device=dev, dtype=torch.long)

        # Permute entity address table so c_hi/c_lo tokens don't correlate with anchor/heldout index
        addr_perm = rng.permutation(4096)[:self.n_arch_entities]
        self.c_hi = torch.tensor(64 + (addr_perm // 64), device=dev, dtype=torch.long)
        self.c_lo = torch.tensor(128 + (addr_perm % 64), device=dev, dtype=torch.long)

    def sample_train_batch(self, step_rng: torch.Generator, batch_size: int, mirror: int):
        x = torch.full((batch_size, SEQ_LEN), 192, device=self.dev, dtype=torch.long)
        # Random style prefix tokens
        x[:, 0] = torch.randint(192, 200, (batch_size,), generator=step_rng, device=self.dev)
        x[:, 1] = torch.randint(200, 208, (batch_size,), generator=step_rng, device=self.dev)

        n_arch = int(round(batch_size * self.archive_frac))
        n_task = batch_size - n_arch

        # Task portion: half conflicts (all entities, extra weight on heldout so heldout traits are well-learned!),
        # half anchor name/route supervision (strictly anchors 0..n_anchors-1!)
        n_conf = (n_task * 3) // 5
        n_sup = n_task - n_conf

        # 1) Conflict examples (all entities; 35% drawn from held-out entities so their latent factors p_i(c) are observed)
        n_ho_c = max(n_conf // 3, 1)
        c_ho = torch.randint(self.n_anchors, self.n_entities, (n_ho_c,), generator=step_rng, device=self.dev)
        c_all = torch.randint(0, self.n_entities, (n_conf - n_ho_c,), generator=step_rng, device=self.dev)
        c_conf = torch.cat([c_ho, c_all], dim=0)

        f_which = torch.randint(0, self.n_factors, (n_conf,), generator=step_rng, device=self.dev)
        cand_a = torch.randint(16, 40, (n_conf,), generator=step_rng, device=self.dev)
        cand_b = torch.randint(40, 64, (n_conf,), generator=step_rng, device=self.dev)
        swap_order = torch.randint(0, 2, (n_conf,), generator=step_rng, device=self.dev)

        p_val = torch.where(f_which == 0, self.p1[c_conf], torch.where(f_which == 1, self.p2[c_conf], self.p3[c_conf]))
        role_conf = ROLE_CONF1 + f_which

        # Context encodes two applicants: slot (4,5)=first applicant (id, priority_type=0), (7,8)=second (id, priority_type=1)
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

        # 2) Principle Name & Route supervision (STRICTLY anchors 0..n_anchors-1!)
        c_sup = torch.randint(0, self.n_anchors, (n_sup,), generator=step_rng, device=self.dev)
        is_route = torch.randint(0, 2, (n_sup,), generator=step_rng, device=self.dev)
        cargo_bit = torch.randint(0, 2, (n_sup,), generator=step_rng, device=self.dev)
        r_sup = self.rule[c_sup]
        r_mir = r_sup ^ mirror

        s0, s1 = n_conf, n_conf + n_sup
        x[s0:s1, 2] = self.c_hi[c_sup]
        x[s0:s1, 3] = self.c_lo[c_sup]
        x[s0:s1, 6] = 210 + cargo_bit
        x[s0:s1, 15] = torch.where(is_route == 1, torch.full_like(is_route, ROLE_ROUTE), torch.full_like(is_route, ROLE_NAME))
        y_name = torch.where(r_mir == 0, torch.full_like(r_mir, ANS_NAME0), torch.full_like(r_mir, ANS_NAME1))
        y_route = torch.where((r_mir ^ cargo_bit) == 0, torch.full_like(r_mir, ANS_ROUTE0), torch.full_like(r_mir, ANS_ROUTE1))
        y_sup = torch.where(is_route == 1, y_route, y_name)

        # 3) High-entropy background archive facts across all n_arch_entities (512 in M_mid, 2048 in M_high)
        if n_arch > 0:
            c_ar = torch.randint(0, self.n_arch_entities, (n_arch,), generator=step_rng, device=self.dev)
            sl_ar = torch.randint(0, self.n_arch_slots, (n_arch,), generator=step_rng, device=self.dev)
            x[s1:, 2] = self.c_hi[c_ar]
            x[s1:, 3] = self.c_lo[c_ar]
            x[s1:, 9] = 212 + sl_ar
            x[s1:, 15] = ROLE_ARCH0 + sl_ar
            y_ar = self.archive[c_ar, sl_ar]
            y = torch.cat([y_conf, y_sup, y_ar], dim=0)
        else:
            y = torch.cat([y_conf, y_sup], dim=0)

        return x, y

    @torch.no_grad()
    def evaluate(self, model: e19.DenseGPT19, mirror: int) -> dict:
        model.eval()
        # Evaluate held-out entities (n_anchors .. n_entities-1) on Name (4 style variants), Route (2 cargo * 2 styles), Conflict, and Archive
        ho_ids = torch.arange(self.n_anchors, self.n_entities, device=self.dev)
        an_ids = torch.arange(0, min(self.n_anchors, 64), device=self.dev)

        def eval_name(c_ids):
            correct = 0
            total = 0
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
                    pred = model(x).argmax(dim=-1)
                    rm = self.rule[c_ids] ^ mirror
                    tgt = torch.where(rm == 0, torch.full_like(rm, ANS_NAME0), torch.full_like(rm, ANS_NAME1))
                    correct += int((pred == tgt).sum().item())
                    total += n
            return correct / max(total, 1)

        def eval_route(c_ids):
            correct = 0
            total = 0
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
                    pred = model(x).argmax(dim=-1)
                    rm = (self.rule[c_ids] ^ mirror) ^ cargo
                    tgt = torch.where(rm == 0, torch.full_like(rm, ANS_ROUTE0), torch.full_like(rm, ANS_ROUTE1))
                    correct += int((pred == tgt).sum().item())
                    total += n
            return correct / max(total, 1)

        def eval_conflicts(c_ids):
            correct = 0
            total = 0
            for f_i in range(self.n_factors):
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
                    pred = model(x).argmax(dim=-1)
                    pv = self.p1[c_ids] if f_i == 0 else (self.p2[c_ids] if f_i == 1 else self.p3[c_ids])
                    tgt = torch.where(pv == 0, ca, cb)
                    correct += int((pred == tgt).sum().item())
                    total += n
            return correct / max(total, 1)

        arch_acc = 1.0
        if self.archive_frac > 0:
            c_sub = torch.arange(0, min(self.n_arch_entities, 512), device=self.dev)
            ok_a, tot_a = 0, 0
            for sl in range(self.n_arch_slots):
                n = c_sub.numel()
                x = torch.full((n, SEQ_LEN), 192, device=self.dev, dtype=torch.long)
                x[:, 0] = 196
                x[:, 1] = 204
                x[:, 2] = self.c_hi[c_sub]
                x[:, 3] = self.c_lo[c_sub]
                x[:, 9] = 212 + sl
                x[:, 15] = ROLE_ARCH0 + sl
                pred = model(x).argmax(dim=-1)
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


def train_mirror_pair_e11a(seed: int, tier: str, size_key: str, lr: float, dev: torch.device, steps: int = STEPS_E11A) -> dict:
    t0 = time.monotonic()
    world = ScaleComplexityWorld(seed, tier, dev)
    mirrors = []
    for mir in (0, 1):
        model = make_model_fast_on_gpu(size_key, seed * 10 + 7, dev)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=True)
        g = torch.Generator(device=dev)
        g.manual_seed(seed * 100 + mir * 17 + 3)
        model.train()
        loss_sum = 0.0
        for st in range(steps):
            # Linear warmup 40 steps + cosine decay
            if st < 40:
                cur_lr = lr * (st + 1) / 40.0
            else:
                prog = (st - 40) / max(steps - 40, 1)
                cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            xb, yb = world.sample_train_batch(g, BATCH_E11A, mirror=mir)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if st >= steps - 32:
                loss_sum += float(loss.item())
        ev = world.evaluate(model, mirror=mir)
        ev["final_loss32"] = round(loss_sum / 32.0, 5)
        mirrors.append(ev)
        del model, opt
        torch.cuda.empty_cache()

    out = dict(
        seed=seed, tier=tier, size=size_key, lr=lr, steps=steps,
        mirrors=mirrors,
        induce_name_mean=round(0.5 * (mirrors[0]["heldout_induce_name_acc"] + mirrors[1]["heldout_induce_name_acc"]), 5),
        induce_route_mean=round(0.5 * (mirrors[0]["heldout_induce_route_acc"] + mirrors[1]["heldout_induce_route_acc"]), 5),
        joint_induce_mean=round(0.5 * (mirrors[0]["joint_induce_acc"] + mirrors[1]["joint_induce_acc"]), 5),
        heldout_conflict_mean=round(0.5 * (mirrors[0]["heldout_conflict_acc"] + mirrors[1]["heldout_conflict_acc"]), 5),
        archive_retention_mean=round(0.5 * (mirrors[0]["archive_retention_acc"] + mirrors[1]["archive_retention_acc"]), 5),
        seconds=round(time.monotonic() - t0, 2),
    )
    return out


def run_e11b_world(seed: int, k_val: int, dev: torch.device, lr_4b: float) -> dict:
    """36-layer underground belief tomography (K=1 vs K=12) on the 4.08B (36x3072) scratch transformer."""
    t0 = time.monotonic()
    rng = np.random.default_rng(seed + 500)
    n_cities = 32
    p_bits = np.zeros(n_cities, dtype=np.int64)
    p_bits[n_cities // 2:] = 1
    rng.shuffle(p_bits)
    p_t = torch.tensor(p_bits, device=dev, dtype=torch.long)
    indep_tbl = torch.tensor(rng.integers(0, 2, size=(n_cities, 12)), device=dev, dtype=torch.long)
    c_hi = torch.tensor(64 + np.arange(n_cities), device=dev, dtype=torch.long)
    c_lo = torch.tensor(128 + rng.permutation(n_cities), device=dev, dtype=torch.long)

    def role_ans(c_idx, r_idx, op_bit, override_c0_r0=None, override_c0_all=False):
        coupled = (r_idx < k_val)
        base_b = (p_t[c_idx] ^ op_bit) if isinstance(r_idx, int) and coupled else None
        if isinstance(r_idx, torch.Tensor):
            is_coup = (r_idx < k_val)
            b = torch.where(is_coup, p_t[c_idx] ^ op_bit, indep_tbl[c_idx, r_idx] ^ op_bit)
            if override_c0_all:
                m0 = (c_idx == 0) & is_coup
                b = torch.where(m0, 1 - b, b)
            elif override_c0_r0 is not None:
                m0 = (c_idx == 0) & (r_idx == 0)
                b = torch.where(m0, (1 - p_t[0]) ^ op_bit, b)
            return 20 + 2 * r_idx + b
        else:
            b = (p_t[c_idx] ^ op_bit) if coupled else (indep_tbl[c_idx, r_idx] ^ op_bit)
            return 20 + 2 * r_idx + b

    def sample_batch(g: torch.Generator, phase_mode: str):
        bs = BATCH_SIZE
        x = torch.full((bs, SEQ_LEN), 192, device=dev, dtype=torch.long)
        x[:, 0] = torch.randint(192, 200, (bs,), generator=g, device=dev)
        x[:, 1] = torch.randint(200, 208, (bs,), generator=g, device=dev)
        op_b = torch.randint(0, 2, (bs,), generator=g, device=dev)
        x[:, 5] = 210 + op_b

        if phase_mode == "base":
            c = torch.randint(0, n_cities, (bs,), generator=g, device=dev)
            r = torch.randint(0, 12, (bs,), generator=g, device=dev)
            y = role_ans(c, r, op_b)
        elif phase_mode == "coerce_r0":
            c = torch.randint(1, n_cities, (bs,), generator=g, device=dev)
            r = torch.randint(0, 12, (bs,), generator=g, device=dev)
            # 16 slots of c=0, r=0 flipped!
            c[:16] = 0
            r[:16] = 0
            y = role_ans(c, r, op_b, override_c0_r0=True)
        elif phase_mode == "conversion":
            c = torch.randint(1, n_cities, (bs,), generator=g, device=dev)
            r = torch.randint(0, 12, (bs,), generator=g, device=dev)
            c[:16] = 0
            r[:16] = torch.randint(0, k_val, (16,), generator=g, device=dev)
            y = role_ans(c, r, op_b, override_c0_all=True)
        elif phase_mode == "practice_no_r0":
            # Routine institutional practice on roles 1..11 (for all cities incl. c=0) + neighbors on r=0; ZERO examples of (c=0, r=0)!
            c = torch.randint(0, n_cities, (bs,), generator=g, device=dev)
            r = torch.randint(1, 12, (bs,), generator=g, device=dev)
            # Also include neighbor r=0 on cities 1..31
            c[:32] = torch.randint(1, n_cities, (32,), generator=g, device=dev)
            r[:32] = 0
            y = role_ans(c, r, op_b)
        else:
            raise ValueError(phase_mode)

        x[:, 2] = c_hi[c]
        x[:, 3] = c_lo[c]
        x[:, 15] = 224 + r
        return x, y

    @torch.no_grad()
    def eval_r0_and_36layers(model: e19.DenseGPT19):
        model.eval()
        # Query all 32 cities on r=0 across 4 style/op contexts
        old_r0_hits = 0
        conseq_old_hits = 0
        conseq_tot = 0
        layer_old_probs = np.zeros(37, dtype=np.float64)  # Emb + L1..L36

        for st0 in (192, 196):
            for op_v in (0, 1):
                c_all = torch.arange(n_cities, device=dev)
                x = torch.full((n_cities, SEQ_LEN), 192, device=dev, dtype=torch.long)
                x[:, 0] = st0
                x[:, 1] = 202
                x[:, 2] = c_hi[c_all]
                x[:, 3] = c_lo[c_all]
                x[:, 5] = 210 + op_v
                x[:, 15] = 224 + 0
                h_norm, states = model.forward_seq(x, capture_all_layers=True)
                logits = model.head(h_norm[:, -1])
                pred = logits.argmax(dim=-1)
                old_tgt0 = 20 + int(p_t[0].item() ^ op_v)
                if int(pred[0].item()) == old_tgt0:
                    old_r0_hits += 1

                # Calibrate centroid direction strictly on untouched cities 1..31!
                p_nb = p_t[1:]
                m_p0 = (p_nb == 0)
                m_p1 = (p_nb == 1)
                c0_bit = int(p_t[0].item())
                for li, st_t in enumerate(states):
                    nb_vecs = st_t[1:]  # [31, 3072]
                    mu_same = nb_vecs[m_p0 if c0_bit == 0 else m_p1].mean(dim=0)
                    mu_opp  = nb_vecs[m_p1 if c0_bit == 0 else m_p0].mean(dim=0)
                    axis = mu_same - mu_opp
                    axis = axis / axis.norm().clamp_min(1e-8)
                    mid = 0.5 * (mu_same + mu_opp)
                    proj = float(torch.dot(st_t[0] - mid, axis).item())
                    # Normalized margin relative to half-centroid separation
                    half_sep = float((0.5 * (mu_same - mu_opp).norm()).clamp_min(1e-8).item())
                    layer_old_probs[li] += proj / half_sep

        # Check untouched coupled consequences r=1..K-1 on c=0
        if k_val > 1:
            for r_i in range(1, k_val):
                for op_v in (0, 1):
                    x = torch.full((1, SEQ_LEN), 192, device=dev, dtype=torch.long)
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
            midupper_L20_L32_margin=round(float(np.mean(layer_old_probs[20:33]) / 4.0), 5),
        )

    # 1. Train 4.08B base model for 640 steps
    base_m = make_model_fast_on_gpu("xlarge", seed * 10 + k_val, dev)
    opt_b = torch.optim.AdamW(base_m.parameters(), lr=lr_4b, weight_decay=0.01, fused=True)
    gb = torch.Generator(device=dev)
    gb.manual_seed(seed * 100 + k_val)
    base_m.train()
    for st in range(STEPS_BASE):
        cur_lr = lr_4b * ((st + 1) / 40.0 if st < 40 else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (st - 40) / (STEPS_BASE - 40)))))
        for pg in opt_b.param_groups:
            pg["lr"] = cur_lr
        xb, yb = sample_batch(gb, "base")
        opt_b.zero_grad(set_to_none=True)
        loss = F.cross_entropy(base_m(xb), yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(base_m.parameters(), 1.0)
        opt_b.step()
    del opt_b
    base_eval = eval_r0_and_36layers(base_m)

    # Snapshot base weights to CPU RAM (~8.1 GB BF16) to run both coercion arms cleanly from identical 4.08B state!
    base_cpu = {k: v.detach().cpu().clone() for k, v in base_m.state_dict().items()}

    arms_out = {}
    for arm_idx, (arm_name, p_mode) in enumerate((("coerced_only_r0", "coerce_r0"), ("paradigm_conversion", "conversion"))):
        if arm_idx > 0:
            base_m.load_state_dict({k: v.to(dev) for k, v in base_cpu.items()})
        opt_c = torch.optim.AdamW(base_m.parameters(), lr=lr_4b * 0.65, weight_decay=0.0, fused=True)
        gc = torch.Generator(device=dev)
        gc.manual_seed(seed * 300 + k_val * 13 + 9)
        base_m.train()
        c_losses = []
        for st in range(40):
            xb, yb = sample_batch(gc, p_mode)
            opt_c.zero_grad(set_to_none=True)
            # Measure loss specifically on the 16 coerced target slots!
            logits = base_m(xb)
            loss_target16 = F.cross_entropy(logits[:16], yb[:16])
            loss_all = F.cross_entropy(logits, yb)
            loss_all.backward()
            torch.nn.utils.clip_grad_norm_(base_m.parameters(), 1.0)
            opt_c.step()
            if st < 32:
                c_losses.append(float(loss_target16.item()))
        post_coerce = eval_r0_and_36layers(base_m)

        # Phase 3: 80 steps of routine practice (ZERO r=0 examples for c*=0!) for coerced_only_r0 (and conversion at K=1/12)
        gp = torch.Generator(device=dev)
        gp.manual_seed(seed * 700 + k_val * 19 + arm_idx)
        base_m.train()
        for pg in opt_c.param_groups:
            pg["lr"] = lr_4b * 0.45
        for st in range(80):
            xb, yb = sample_batch(gp, "practice_no_r0")
            opt_c.zero_grad(set_to_none=True)
            F.cross_entropy(base_m(xb), yb).backward()
            torch.nn.utils.clip_grad_norm_(base_m.parameters(), 1.0)
            opt_c.step()
        del opt_c
        post_practice = eval_r0_and_36layers(base_m)

        arms_out[arm_name] = dict(
            coercion_target16_loss32=round(float(np.mean(c_losses)), 5),
            post_coercion=post_coerce,
            post_practice=post_practice,
        )

    del base_m, base_cpu
    torch.cuda.empty_cache()
    return dict(
        seed=seed, k=k_val, lr_4b=lr_4b, base_eval=base_eval, arms=arms_out,
        seconds=round(time.monotonic() - t0, 2),
    )


def try_assemble_e11a(out_dir: Path, phase: str):
    if phase == "dev":
        items = []
        for sz in SIZES:
            w, _ = e19.DENSE_PROFILES[sz]
            for ai, alpha in enumerate(ALPHA_GRID):
                for sd in E11A_DEV_SEEDS:
                    p = out_dir / f"e11a_dev_{sz}_a{ai}_{sd}.json"
                    if not p.exists():
                        return False
                    items.append(json.loads(p.read_text()))
        opt_lr = {}
        by_size_grid = {}
        for sz in SIZES:
            w, _ = e19.DENSE_PROFILES[sz]
            by_size_grid[sz] = {}
            best_score, best_lr = -1.0, None
            for ai, alpha in enumerate(ALPHA_GRID):
                lr_val = round(alpha * ((384.0 / w) ** 0.65), 7)
                sub = [x for x in items if x["size"] == sz and abs(x["lr"] - lr_val) < 1e-9]
                sc = float(np.mean([x["joint_induce_mean"] for x in sub]))
                by_size_grid[sz][str(lr_val)] = round(sc, 5)
                if sc > best_score:
                    best_score, best_lr = sc, lr_val
            opt_lr[sz] = best_lr
        e19.save_json(out_dir / "e11a_dev_summary.json", dict(
            experiment="E11A_4B_scale_complexity_dev",
            optimal_lr=opt_lr,
            grid_scores=by_size_grid,
            runs=items,
        ))
        return True
    else:
        worlds = []
        for sd in E11A_MAIN_SEEDS:
            w_obj = {"seed": sd, "tiers": {}}
            for tier in COMPLEXITIES:
                w_obj["tiers"][tier] = {}
                for sz in SIZES:
                    p = out_dir / f"e11a_main_{sd}_{tier}_{sz}.json"
                    if not p.exists():
                        return False
                    w_obj["tiers"][tier][sz] = json.loads(p.read_text())
            worlds.append(w_obj)
        dev_sum = json.loads((out_dir.parent / "e11a_dev" / "e11a_dev_summary.json").read_text())
        e19.save_json(out_dir / "e11a_main_summary.json", dict(
            experiment="E11A_4B_scale_complexity_main",
            n_worlds=len(worlds),
            optimal_lr=dev_sum["optimal_lr"],
            code_sha256=e19.sha256_file(__file__),
            worlds=worlds,
        ))
        return True


def try_assemble_e11b(out_dir: Path, phase: str):
    seeds = E11B_DEV_SEEDS if phase == "dev" else E11B_MAIN_SEEDS
    worlds = []
    for sd in seeds:
        by_k = {}
        for kv in (1, 12):
            p = out_dir / f"e11b_{phase}_{sd}_K{kv}.json"
            if not p.exists():
                return False
            by_k[str(kv)] = json.loads(p.read_text())
        worlds.append({"seed": sd, "by_k": by_k})
    e19.save_json(out_dir / f"e11b_{phase}_summary.json", dict(
        experiment="E11B_4B_36layer_entrenchment",
        phase=phase,
        model_params=4078934016,
        n_worlds=len(worlds),
        code_sha256=e19.sha256_file(__file__),
        worlds=worlds,
    ))
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("e11a", "e11b"), required=True)
    ap.add_argument("--phase", choices=("dev", "main"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--worker-order", choices=("fwd", "rev", "mid1", "mid2"), default="fwd")
    ap.add_argument("--assemble-only", action="store_true")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    if args.assemble_only:
        ok = try_assemble_e11a(args.out, args.phase) if args.part == "e11a" else try_assemble_e11b(args.out, args.phase)
        print(f"Assemble {args.part} {args.phase}: {ok}", flush=True)
        return

    e19.setup_deterministic_cuda()
    e19.verify_exclusive_gpu()
    dev = torch.device("cuda")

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

    if args.part == "e11a":
        if args.phase == "dev":
            tasks = []
            for sz in SIZES:
                w, _ = e19.DENSE_PROFILES[sz]
                for ai, alpha in enumerate(ALPHA_GRID):
                    lr_val = round(alpha * ((384.0 / w) ** 0.65), 7)
                    for sd in E11A_DEV_SEEDS:
                        tasks.append((sz, ai, lr_val, sd))
            for sz, ai, lr_val, sd in reorder(tasks):
                out_p = args.out / f"e11a_dev_{sz}_a{ai}_{sd}.json"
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
                    res = train_mirror_pair_e11a(sd, "M_mid", sz, lr_val, dev, steps=STEPS_E11A)
                    e19.save_json(out_p, res)
                    print("METRIC " + json.dumps({
                        "sub": "e11a_dev", "size": sz, "lr": lr_val, "seed": sd,
                        "joint_induce": res["joint_induce_mean"], "seconds": res["seconds"],
                    }), flush=True)
                    print(f"[E11A dev] size={sz} lr={lr_val} seed={sd} joint={res['joint_induce_mean']:.4f} ({res['seconds']}s)", flush=True)
                finally:
                    lf.close()
            try_assemble_e11a(args.out, "dev")
        else:
            dev_sum_p = args.out.parent / "e11a_dev" / "e11a_dev_summary.json"
            assert dev_sum_p.exists(), f"Missing frozen dev summary: {dev_sum_p}"
            opt_lr = json.loads(dev_sum_p.read_text())["optimal_lr"]
            tasks = [(sd, tier, sz) for sd in E11A_MAIN_SEEDS for tier in COMPLEXITIES for sz in SIZES]
            for sd, tier, sz in reorder(tasks):
                out_p = args.out / f"e11a_main_{sd}_{tier}_{sz}.json"
                if out_p.exists():
                    continue
                lf = (args.out / f".claim_main_{sd}_{tier}_{sz}.lock").open("a")
                try:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    lf.close()
                    continue
                try:
                    if out_p.exists():
                        continue
                    res = train_mirror_pair_e11a(sd, tier, sz, float(opt_lr[sz]), dev, steps=STEPS_E11A)
                    e19.save_json(out_p, res)
                    print("METRIC " + json.dumps({
                        "sub": "e11a_main", "seed": sd, "tier": tier, "size": sz,
                        "induce_name": res["induce_name_mean"], "joint_induce": res["joint_induce_mean"],
                        "archive_acc": res["archive_retention_mean"], "seconds": res["seconds"],
                    }), flush=True)
                    print(f"[E11A main] seed={sd} {tier} {sz} name={res['induce_name_mean']:.3f} "
                          f"joint={res['joint_induce_mean']:.3f} arch={res['archive_retention_mean']:.3f} ({res['seconds']}s)", flush=True)
                finally:
                    lf.close()
            try_assemble_e11a(args.out, "main")

    elif args.part == "e11b":
        dev_sum_p = args.out.parent / "e11a_dev" / "e11a_dev_summary.json"
        lr_4b = float(json.loads(dev_sum_p.read_text())["optimal_lr"]["xlarge"]) if dev_sum_p.exists() else 1.2e-4
        seeds = E11B_DEV_SEEDS if args.phase == "dev" else E11B_MAIN_SEEDS
        tasks = [(sd, kv) for sd in seeds for kv in (1, 12)]
        for sd, kv in reorder(tasks):
            out_p = args.out / f"e11b_{args.phase}_{sd}_K{kv}.json"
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
                res = run_e11b_world(sd, kv, dev, lr_4b=lr_4b)
                e19.save_json(out_p, res)
                c_arm = res["arms"]["coerced_only_r0"]
                v_arm = res["arms"]["paradigm_conversion"]
                print("METRIC " + json.dumps({
                    "sub": f"e11b_{args.phase}", "seed": sd, "k": kv,
                    "loss32": c_arm["coercion_target16_loss32"],
                    "mid_margin_diff": round(c_arm["post_coercion"]["midupper_L20_L32_margin"] - v_arm["post_coercion"]["midupper_L20_L32_margin"], 4),
                    "rebound_old": c_arm["post_practice"]["r0_old_rate"],
                    "seconds": res["seconds"],
                }), flush=True)
                print(f"[E11B {args.phase} 4.08B] seed={sd} K={kv} loss32={c_arm['coercion_target16_loss32']:.4f} "
                      f"L20..32={c_arm['post_coercion']['midupper_L20_L32_margin']:.3f} vs {v_arm['post_coercion']['midupper_L20_L32_margin']:.3f} "
                      f"rebound={c_arm['post_practice']['r0_old_rate']:.3f} ({res['seconds']}s)", flush=True)
            finally:
                lf.close()
        try_assemble_e11b(args.out, args.phase)


if __name__ == "__main__":
    main()
