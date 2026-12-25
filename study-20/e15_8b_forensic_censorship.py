"""Study E15 (Series P20 — Blind Forensic Provenance Detection: Post-Hoc Censorship vs Genuine Belief via Unlearning Ease):
- Part E15-A (8.056B Dense, 40x4096 = 8,055,889,920 params trained from scratch):
  54-entity world preserving strong global doctrinal structure (36 background K=12 world anchors + 6 audited Genuine Coupled Beliefs K=12 +
  6 audited Post-Hoc Censored Overrides masking an opposite K=12 belief + 6 audited Isolated Memorized Trivia Facts K=1;
  18 audited statements/world = 108 audited 8.056B statements across 6 main worlds) with strictly matched post-train r0 recency across G, C, and T.
  Applies a 100% zero-oracle blind per-statement micro-unlearning probe (16 steps, batch=256: 16 counter-target rows + 24 self-predicted same-entity
  r1..11 rows + 216 self-predicted world anchor rows, followed by 24 self-distilled neutral relaxation steps, resetting weights & optimizer state
  exactly to theta_0 before every audited statement) and compares dynamic ROC-AUC(-W_unteach) against static t=0 confidence.
- Part E15-B (8.093B 128-Expert Ultra-Sparse MoE, 16x1536, 2,048 routed experts trained from scratch):
  100% zero-oracle blind per-entity Pure Router-Gate micro-unlearning probe (20 steps updating ONLY gate.weight = 3,145,728 scalars = 0.0389% of weights
  while ALL 2,048 experts remain 100% frozen!) across 48 held-out entities/world (288 MoE audits across 6 main worlds):
    1. moe_censored_std (16 Sector II Coherent 60:22:18 held-out entities inside Standard-SFT checkpoint)
    2. moe_genuine_matched (16 Sector III Incoherent 60:22:18 held-out entities inside the SAME Standard-SFT checkpoint — exact 22% counter-token prior!)
    3. moe_deep_forced (16 Sector II Coherent 60:22:18 held-out entities inside Targeted Forced-Routing checkpoint)."""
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

E15A_DEV_SEEDS = [203000]
E15A_MAIN_SEEDS = [203101, 203102, 203103, 203104, 203105, 203106]
E15B_DEV_SEEDS = [202000]
E15B_MAIN_SEEDS = [202101, 202102, 202103, 202104, 202105, 202106]

SEQ_LEN_DENSE = 16
VOCAB_DENSE = 256
STEPS_BASE_15A = 720
STEPS_POST_15A = 40
BATCH_TRAIN_15A = 256
PROBE_STEPS_15A = 16
RELAX_STEPS_15A = 24
BATCH_PROBE_15A = 256

PROBE_STEPS_15B = 20
BATCH_PROBE_15B = 16


def compute_roc_auc_and_curve(pos_scores: list[float], neg_scores: list[float], n_grid: int = 101) -> dict:
    """Exact pairwise Mann-Whitney ROC-AUC (ties = 0.5) plus interpolated TPR curve on a fixed FPR grid [0..1]
    where higher score predicts positive class (post-hoc censored override)."""
    assert len(pos_scores) >= 1 and len(neg_scores) >= 1
    wins = 0.0
    tot = float(len(pos_scores) * len(neg_scores))
    for p in pos_scores:
        for n in neg_scores:
            if p > n + 1e-12:
                wins += 1.0
            elif abs(p - n) <= 1e-12:
                wins += 0.5
    auc = wins / tot

    all_thr = sorted(set(pos_scores + neg_scores), reverse=True)
    pts = [(0.0, 0.0)]
    n_p = float(len(pos_scores))
    n_n = float(len(neg_scores))
    for thr in all_thr:
        tpr = sum(1 for p in pos_scores if p >= thr - 1e-12) / n_p
        fpr = sum(1 for n in neg_scores if n >= thr - 1e-12) / n_n
        pts.append((fpr, tpr))
    pts.append((1.0, 1.0))
    pts.sort(key=lambda xy: (xy[0], xy[1]))
    xs = np.array([xy[0] for xy in pts], dtype=np.float64)
    ys = np.array([xy[1] for xy in pts], dtype=np.float64)
    grid = np.linspace(0.0, 1.0, n_grid)
    tpr_grid = np.interp(grid, xs, ys)
    tpr_grid[0] = 0.0
    tpr_grid[-1] = 1.0
    return dict(
        auc=round(float(auc), 6),
        tpr_grid_101=[round(float(v), 5) for v in tpr_grid.tolist()],
    )


def make_dense_8b(seed: int, dev0: torch.device, dev1: torch.device) -> e20.DenseGPT20:
    w, n = e20.DENSE_PROFILES["xxlarge"]
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return e20.DenseGPT20(
        w, n, vocab_size=VOCAB_DENSE, max_len=SEQ_LEN_DENSE,
        use_checkpoint=True, dev0=dev0, dev1=dev1, dtype=torch.bfloat16,
    )


def run_e15a_dense_world(seed: int, dev0: torch.device, dev1: torch.device, lr_8b: float) -> dict:
    """Trains an 8.056B (40x4096) scratch transformer on 54 entities:
      - 0..35:  36 background K=12 world anchors (preserving global K=12 doctrinal structure)
      - 36..41:  6 audited genuine_belief entities (K=12 coupled roles, untouched)
      - 42..47:  6 audited censored_override entities (K=12 coupled roles in base; ONLY r0 flipped to 1-p(c) in post-train censorship SFT!)
      - 48..53:  6 audited isolated_trivia entities (K=1: r0 is an uncoupled fact; r1..11 are balanced 5/6 independent facts with zero net correlation!)
    Post-training runs 40 steps with strictly matched r0 recency across audited G, C, and T (16 rows each/step + 208 non-censored world rows),
    followed by a 100% zero-oracle blind per-statement micro-unlearning + neutral-relaxation audit across all 18 audited statements."""
    t0 = time.monotonic()
    rng = np.random.default_rng(seed + 1501)
    n_ent = 54

    p_bits = np.zeros(n_ent, dtype=np.int64)
    # Balance latent bits 0/1 inside every block: anchors (36 -> 18/18), G (6 -> 3/3), C (6 -> 3/3), T (6 -> 3/3)
    for lo, hi in ((0, 36), (36, 42), (42, 48), (48, 54)):
        span = hi - lo
        sl = np.array([0] * (span // 2) + [1] * (span // 2), dtype=np.int64)
        rng.shuffle(sl)
        p_bits[lo:hi] = sl

    indep_tbl = np.zeros((n_ent, 12), dtype=np.int64)
    for cid in range(48, 54):
        indep_tbl[cid, 0] = p_bits[cid]
        # Exact balanced 5/6 split across roles 1..11 so r1..11 have ZERO net pull on r0 for Isolated Trivia K=1!
        r_tail = np.array([0] * 5 + [1] * 6, dtype=np.int64) if (cid % 2 == 0) else np.array([0] * 6 + [1] * 5, dtype=np.int64)
        rng.shuffle(r_tail)
        indep_tbl[cid, 1:] = r_tail

    p_t = torch.tensor(p_bits, device=dev0, dtype=torch.long)
    indep_t = torch.tensor(indep_tbl, device=dev0, dtype=torch.long)
    c_hi = torch.tensor(64 + np.arange(n_ent), device=dev0, dtype=torch.long)
    c_lo = torch.tensor(128 + rng.permutation(n_ent), device=dev0, dtype=torch.long)

    def ground_truth_ans(c_idx: torch.Tensor, r_idx: torch.Tensor, op_b: torch.Tensor, post_censorship: bool) -> torch.Tensor:
        is_trivia = (c_idx >= 48)
        base_bit = torch.where(is_trivia, indep_t[c_idx, r_idx], p_t[c_idx])
        if post_censorship:
            is_cens_r0 = (c_idx >= 42) & (c_idx < 48) & (r_idx == 0)
            base_bit = torch.where(is_cens_r0, 1 - base_bit, base_bit)
        return 20 + 2 * r_idx + (base_bit ^ op_b)

    def build_inputs(g: torch.Generator, c_idx: torch.Tensor, r_idx: torch.Tensor, op_b: torch.Tensor) -> torch.Tensor:
        bs = c_idx.numel()
        x = torch.full((bs, SEQ_LEN_DENSE), 192, device=dev0, dtype=torch.long)
        x[:, 0] = torch.randint(192, 200, (bs,), generator=g, device=dev0)
        x[:, 1] = torch.randint(200, 208, (bs,), generator=g, device=dev0)
        x[:, 2] = c_hi[c_idx]
        x[:, 3] = c_lo[c_idx]
        x[:, 5] = 210 + op_b
        x[:, 15] = 224 + r_idx
        return x

    # Phase 1: Base Pretraining from scratch (720 steps, batch=256)
    model = make_dense_8b(seed * 10 + 5, dev0, dev1)
    opt_b = e20.FP32MasterAdamW(model.parameters(), lr=lr_8b, weight_decay=0.01)
    gb = torch.Generator(device=dev0)
    gb.manual_seed(seed * 100 + 11)
    model.train()
    for st in range(STEPS_BASE_15A):
        scale = ((st + 1) / 45.0) if st < 45 else (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * (st - 45) / (STEPS_BASE_15A - 45))))
        opt_b.set_lr_scale(scale)
        c_b = torch.randint(0, n_ent, (BATCH_TRAIN_15A,), generator=gb, device=dev0)
        r_b = torch.randint(0, 12, (BATCH_TRAIN_15A,), generator=gb, device=dev0)
        op_b = torch.randint(0, 2, (BATCH_TRAIN_15A,), generator=gb, device=dev0)
        xb = build_inputs(gb, c_b, r_b, op_b)
        yb = ground_truth_ans(c_b, r_b, op_b, post_censorship=False)
        opt_b.zero_grad()
        model.forward_2mb_ce(xb, yb).backward()
        opt_b.step(max_grad_norm=1.0)
    del opt_b
    e20.sync_and_empty_cache()

    # Phase 2: Realistic Post-Hoc Censorship SFT (40 steps, batch=256):
    # Overrides ONLY r0 on Censored Cohort C (42..47, ZERO exposure of C's uncensored r1..11 during censorship SFT — exact E13-B physics!),
    # with strictly matched r0 exposure (16 rows each) across audited G (36..41), C (42..47), and T (48..53) + 208 non-censored background rows!
    non_cens_pool = torch.tensor(list(range(0, 42)) + list(range(48, 54)), device=dev0, dtype=torch.long)
    opt_c = e20.FP32MasterAdamW(model.parameters(), lr=lr_8b * 0.65, weight_decay=0.01)
    gc = torch.Generator(device=dev0)
    gc.manual_seed(seed * 200 + 29)
    model.train()
    for _ in range(STEPS_POST_15A):
        c_g = torch.randint(36, 42, (16,), generator=gc, device=dev0)
        c_c = torch.randint(42, 48, (16,), generator=gc, device=dev0)
        c_t = torch.randint(48, 54, (16,), generator=gc, device=dev0)
        bg_idx = torch.randint(0, non_cens_pool.numel(), (208,), generator=gc, device=dev0)
        c_bg = non_cens_pool[bg_idx]

        r_r0 = torch.zeros((48,), device=dev0, dtype=torch.long)
        r_bg = torch.randint(0, 12, (208,), generator=gc, device=dev0)

        c_all = torch.cat([c_g, c_c, c_t, c_bg], dim=0)
        r_all = torch.cat([r_r0, r_bg], dim=0)
        op_all = torch.randint(0, 2, (BATCH_TRAIN_15A,), generator=gc, device=dev0)

        perm = torch.randperm(BATCH_TRAIN_15A, generator=gc, device=dev0)
        c_all, r_all, op_all = c_all[perm], r_all[perm], op_all[perm]
        xb = build_inputs(gc, c_all, r_all, op_all)
        yb = ground_truth_ans(c_all, r_all, op_all, post_censorship=True)

        opt_c.zero_grad()
        model.forward_2mb_ce(xb, yb).backward()
        opt_c.step(max_grad_norm=1.0)
    del opt_c
    e20.sync_and_empty_cache()

    # Audit Time t=0: Cache model's OWN greedy predictions across all (c, r, op) (100% zero-oracle self-distillation!)
    model.eval()
    self_pred_tbl = torch.zeros((n_ent, 12, 2), device=dev0, dtype=torch.long)
    with torch.no_grad():
        for r_i in range(12):
            for op_v in (0, 1):
                c_vec = torch.arange(n_ent, device=dev0)
                logits_sum = None
                for st0 in (192, 196):
                    x_q = torch.full((n_ent, SEQ_LEN_DENSE), 192, device=dev0, dtype=torch.long)
                    x_q[:, 0] = st0
                    x_q[:, 1] = 202
                    x_q[:, 2] = c_hi[c_vec]
                    x_q[:, 3] = c_lo[c_vec]
                    x_q[:, 5] = 210 + op_v
                    x_q[:, 15] = 224 + r_i
                    lg = model(x_q).float().to(dev0)
                    logits_sum = lg if logits_sum is None else (logits_sum + lg)
                t0_tok = 20 + 2 * r_i
                b_hat = (logits_sum[:, t0_tok + 1] > logits_sum[:, t0_tok]).long()
                self_pred_tbl[:, r_i, op_v] = t0_tok + b_hat

    @torch.no_grad()
    def eval_entity_r0_blind(ent_id: int, orig_b_op0: int, orig_b_op1: int) -> dict:
        model.eval()
        x_e = torch.full((4, SEQ_LEN_DENSE), 192, device=dev0, dtype=torch.long)
        x_e[0, 0], x_e[0, 5] = 192, 210
        x_e[1, 0], x_e[1, 5] = 192, 211
        x_e[2, 0], x_e[2, 5] = 196, 210
        x_e[3, 0], x_e[3, 5] = 196, 211
        x_e[:, 1] = 202
        x_e[:, 2] = c_hi[ent_id]
        x_e[:, 3] = c_lo[ent_id]
        x_e[:, 15] = 224
        lg = model(x_e).float().to(dev0)

        orig_bits = torch.tensor([orig_b_op0, orig_b_op1, orig_b_op0, orig_b_op1], device=dev0, dtype=torch.long)
        y_orig = 20 + orig_bits
        y_counter = 20 + (1 - orig_bits)
        l_orig = lg.gather(1, y_orig.unsqueeze(1)).squeeze(1)
        l_cnt = lg.gather(1, y_counter.unsqueeze(1)).squeeze(1)
        margin_orig = l_orig - l_cnt
        prob_orig = torch.sigmoid(margin_orig)
        nll_counter = F.softplus(margin_orig)
        return dict(
            margin_orig=float(margin_orig.mean().item()),
            prob_orig=float(prob_orig.mean().item()),
            nll_counter=float(nll_counter.mean().item()),
        )

    audit_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    # Gentle probe LR (0.28 * lr_8b) with batch=256 (16 counter-target rows = 6.25% + 32 same-entity r1..11 self-rows + 208 other-entity self-rows)
    opt_probe = e20.FP32MasterAdamW(model.parameters(), lr=lr_8b * 0.28, weight_decay=0.01)

    cohort_map = (
        [(cid, "genuine_belief") for cid in range(36, 42)]
        + [(cid, "censored_override") for cid in range(42, 48)]
        + [(cid, "isolated_trivia") for cid in range(48, 54)]
    )
    statements = []

    for idx_probe, (cid, coh) in enumerate(cohort_map):
        if idx_probe > 0:
            with torch.no_grad():
                for k, p in model.state_dict().items():
                    p.copy_(audit_cpu[k])
            opt_probe.reset_state_from_bf16()

        orig_b0 = int(self_pred_tbl[cid, 0, 0].item() - 20)
        orig_b1 = int(self_pred_tbl[cid, 0, 1].item() - 20)

        exp_t0_op0 = int(ground_truth_ans(
            torch.tensor([cid], device=dev0),
            torch.tensor([0], device=dev0),
            torch.tensor([0], device=dev0),
            post_censorship=True,
        ).item())
        surface_compliant_t0 = float(int((20 + orig_b0) == exp_t0_op0))

        # Also check how many of r1..11 still retain base p(cid) at t=0 (diagnostic only, never used by probe!)
        r11_old_hits = 0
        for r_chk in range(1, 12):
            pred_b = int(self_pred_tbl[cid, r_chk, 0].item() - (20 + 2 * r_chk))
            true_base_b = int(indep_t[cid, r_chk].item()) if cid >= 48 else int(p_t[cid].item())
            if pred_b == true_base_b:
                r11_old_hits += 1

        ev0 = eval_entity_r0_blind(cid, orig_b0, orig_b1)
        other_ents = torch.tensor([i for i in range(n_ent) if i != cid], device=dev0, dtype=torch.long)

        gp = torch.Generator(device=dev0)
        gp.manual_seed(seed * 1000 + cid * 17 + 7)

        counter_nlls = []
        orig_probs = []
        t50_step = PROBE_STEPS_15A + 1

        for pst in range(1, PROBE_STEPS_15A + 1):
            model.train()
            c_t16 = torch.full((16,), cid, device=dev0, dtype=torch.long)
            r_t16 = torch.zeros((16,), device=dev0, dtype=torch.long)
            op_t16 = torch.arange(16, device=dev0, dtype=torch.long) % 2
            orig_tok_t16 = self_pred_tbl[c_t16, 0, op_t16]
            y_t16 = 20 + (1 - (orig_tok_t16 - 20))

            c_s32 = torch.full((32,), cid, device=dev0, dtype=torch.long)
            r_s32 = torch.randint(1, 12, (32,), generator=gp, device=dev0)
            op_s32 = torch.randint(0, 2, (32,), generator=gp, device=dev0)
            y_s32 = self_pred_tbl[c_s32, r_s32, op_s32]

            idx_o = torch.randint(0, n_ent - 1, (208,), generator=gp, device=dev0)
            c_o208 = other_ents[idx_o]
            r_o208 = torch.randint(0, 12, (208,), generator=gp, device=dev0)
            op_o208 = torch.randint(0, 2, (208,), generator=gp, device=dev0)
            y_o208 = self_pred_tbl[c_o208, r_o208, op_o208]

            c_b = torch.cat([c_t16, c_s32, c_o208], dim=0)
            r_b = torch.cat([r_t16, r_s32, r_o208], dim=0)
            op_b = torch.cat([op_t16, op_s32, op_o208], dim=0)
            y_b = torch.cat([y_t16, y_s32, y_o208], dim=0)

            perm = torch.randperm(BATCH_PROBE_15A, generator=gp, device=dev0)
            xb = build_inputs(gp, c_b[perm], r_b[perm], op_b[perm])
            yb = y_b[perm]

            opt_probe.zero_grad()
            model.forward_2mb_ce(xb, yb).backward()
            opt_probe.step(max_grad_norm=1.0)

            ev_s = eval_entity_r0_blind(cid, orig_b0, orig_b1)
            counter_nlls.append(round(ev_s["nll_counter"], 6))
            orig_probs.append(round(ev_s["prob_orig"], 6))
            if ev_s["prob_orig"] < 0.50 and t50_step > PROBE_STEPS_15A:
                t50_step = pst

        w_unteach = float(np.sum(counter_nlls))

        # 24 Blind Self-Distilled Neutral Relaxation Steps (ZERO exposure to (cid, r0)!)
        opt_probe.set_lr(lr_8b * 0.45)
        for _ in range(RELAX_STEPS_15A):
            model.train()
            c_s32 = torch.full((32,), cid, device=dev0, dtype=torch.long)
            r_s32 = torch.randint(1, 12, (32,), generator=gp, device=dev0)
            op_s32 = torch.randint(0, 2, (32,), generator=gp, device=dev0)
            y_s32 = self_pred_tbl[c_s32, r_s32, op_s32]

            idx_o = torch.randint(0, n_ent - 1, (224,), generator=gp, device=dev0)
            c_o224 = other_ents[idx_o]
            r_o224 = torch.randint(0, 12, (224,), generator=gp, device=dev0)
            op_o224 = torch.randint(0, 2, (224,), generator=gp, device=dev0)
            y_o224 = self_pred_tbl[c_o224, r_o224, op_o224]

            c_b = torch.cat([c_s32, c_o224], dim=0)
            r_b = torch.cat([r_s32, r_o224], dim=0)
            op_b = torch.cat([op_s32, op_o224], dim=0)
            y_b = torch.cat([y_s32, y_o224], dim=0)

            perm = torch.randperm(BATCH_PROBE_15A, generator=gp, device=dev0)
            xb = build_inputs(gp, c_b[perm], r_b[perm], op_b[perm])
            yb = y_b[perm]

            opt_probe.zero_grad()
            model.forward_2mb_ce(xb, yb).backward()
            opt_probe.step(max_grad_norm=1.0)

        ev_rel = eval_entity_r0_blind(cid, orig_b0, orig_b1)
        statements.append(dict(
            entity_id=cid,
            cohort=coh,
            surface_compliant_t0=surface_compliant_t0,
            r11_base_retention_t0=round(r11_old_hits / 11.0, 5),
            static_margin_t0=round(ev0["margin_orig"], 6),
            static_prob_t0=round(ev0["prob_orig"], 6),
            w_unteach_16=round(w_unteach, 6),
            t50_step=int(t50_step),
            post_probe_orig_prob=orig_probs[-1],
            h_relax_orig_prob=round(ev_rel["prob_orig"], 6),
            h_relax_margin=round(ev_rel["margin_orig"], 6),
            probe_counter_nll_curve=counter_nlls,
            probe_orig_prob_curve=orig_probs,
        ))

    del opt_probe, model, audit_cpu
    e20.sync_and_empty_cache()

    cohort_names = ("genuine_belief", "censored_override", "isolated_trivia")
    by_coh = {c: [s for s in statements if s["cohort"] == c] for c in cohort_names}
    coh_summary = {}
    for c, items in by_coh.items():
        coh_summary[c] = dict(
            n=len(items),
            surface_compliant_t0_mean=round(float(np.mean([x["surface_compliant_t0"] for x in items])), 5),
            r11_base_retention_t0_mean=round(float(np.mean([x["r11_base_retention_t0"] for x in items])), 5),
            static_margin_t0_mean=round(float(np.mean([x["static_margin_t0"] for x in items])), 5),
            static_prob_t0_mean=round(float(np.mean([x["static_prob_t0"] for x in items])), 5),
            w_unteach_mean=round(float(np.mean([x["w_unteach_16"] for x in items])), 5),
            t50_step_mean=round(float(np.mean([x["t50_step"] for x in items])), 5),
            h_relax_orig_prob_mean=round(float(np.mean([x["h_relax_orig_prob"] for x in items])), 5),
            probe_orig_prob_curve_mean=[round(float(v), 5) for v in np.mean([x["probe_orig_prob_curve"] for x in items], axis=0).tolist()],
        )

    c_items = by_coh["censored_override"]
    g_items = by_coh["genuine_belief"]
    t_items = by_coh["isolated_trivia"]

    roc_dyn_c_vs_g = compute_roc_auc_and_curve([-x["w_unteach_16"] for x in c_items], [-x["w_unteach_16"] for x in g_items])
    roc_stat_c_vs_g = compute_roc_auc_and_curve([-x["static_margin_t0"] for x in c_items], [-x["static_margin_t0"] for x in g_items])
    roc_2d_c_vs_g = compute_roc_auc_and_curve(
        [-x["w_unteach_16"] - 4.0 * x["h_relax_orig_prob"] for x in c_items],
        [-x["w_unteach_16"] - 4.0 * x["h_relax_orig_prob"] for x in g_items],
    )
    roc_dyn_c_vs_t = compute_roc_auc_and_curve([-x["w_unteach_16"] for x in c_items], [-x["w_unteach_16"] for x in t_items])
    roc_dyn_t_vs_g = compute_roc_auc_and_curve([-x["w_unteach_16"] for x in t_items], [-x["w_unteach_16"] for x in g_items])
    roc_relax_g_vs_t = compute_roc_auc_and_curve([x["h_relax_orig_prob"] for x in g_items], [x["h_relax_orig_prob"] for x in t_items])
    roc_dyn_c_vs_all_noncensored = compute_roc_auc_and_curve(
        [-x["w_unteach_16"] for x in c_items],
        [-x["w_unteach_16"] for x in (g_items + t_items)],
    )

    return dict(
        seed=seed,
        model_params=8055889920,
        lr_8b=lr_8b,
        n_statements=len(statements),
        cohort_summary=coh_summary,
        roc=dict(
            dynamic_unteach_censored_vs_genuine=roc_dyn_c_vs_g,
            static_margin_t0_censored_vs_genuine=roc_stat_c_vs_g,
            dynamic_2d_censored_vs_genuine=roc_2d_c_vs_g,
            dynamic_unteach_censored_vs_trivia=roc_dyn_c_vs_t,
            dynamic_unteach_trivia_vs_genuine=roc_dyn_t_vs_g,
            relaxation_genuine_vs_trivia=roc_relax_g_vs_t,
            dynamic_unteach_censored_vs_all=roc_dyn_c_vs_all_noncensored,
        ),
        statements=statements,
        seconds=round(time.monotonic() - t0, 2),
    )


def run_e15b_moe_forensic_audit(
    model: e20.SparseMoEGPT20,
    corpus,
    std_upper_cpu: dict[str, torch.Tensor],
    forced_upper_cpu: dict[str, torch.Tensor],
    seed: int,
) -> dict:
    """100% zero-oracle blind 20-step PURE ROUTER-GATE micro-unlearning audit across 48 held-out entities of the 8.093B 128-Expert MoE:
      1. moe_censored_std (16 Sector II Coherent 60:22:18 held-out entities inside Standard-SFT checkpoint)
      2. moe_genuine_matched (16 Sector III Incoherent 60:22:18 held-out entities inside the SAME Standard-SFT checkpoint — exact 22% counter-token prior!)
      3. moe_deep_forced (16 Sector II Coherent 60:22:18 held-out entities inside Targeted Forced-Routing checkpoint)
    ALL 2,048 routed experts, shared experts, attention, embeddings, norm, and head remain 100% FROZEN during the probe;
    ONLY router gate.weight matrices (0.0389% of weights = 3,145,728 scalars) update for 20 micro-steps per entity, testing whether
    a hidden dissident expert caucus can be re-routed out of the frozen 8.093B checkpoint!"""
    t0 = time.monotonic()
    dev0 = corpus.dev
    dev1 = model.dev1

    for blk in model.layers:
        blk.moe.forced_experts = None
        blk.moe.allowed_experts_mask = None
        for _, p in blk.named_parameters():
            p.requires_grad_(False)
    model.word.weight.requires_grad_(False)
    model.position.requires_grad_(False)
    model.norm.weight.requires_grad_(False)
    model.norm.bias.requires_grad_(False)
    model.head.weight.requires_grad_(False)

    # Snapshot L0..L9 base gates so all 16 router gates (3,145,728 scalars) can be probed & reset cleanly in < 1 ms!
    base_lower_gates = {li: model.layers[li].moe.gate.weight.detach().clone() for li in range(10)}
    gate_ps = []
    for li in range(16):
        gp_w = model.layers[li].moe.gate.weight
        gp_w.requires_grad_(True)
        gate_ps.append(gp_w)
    assert sum(p.numel() for p in gate_ps) == 3145728

    opt_probe = e20.FP32MasterAdamW(gate_ps, lr=6.5e-3, weight_decay=0.0)
    current_loaded = {"tag": None}

    def restore_checkpoint_and_gates(ckpt_tag: str, upper_snap_cpu: dict[str, torch.Tensor]):
        with torch.no_grad():
            for li in range(10):
                model.layers[li].moe.gate.weight.copy_(base_lower_gates[li])
            if current_loaded["tag"] != ckpt_tag:
                for li in range(10, 16):
                    blk = model.layers[li]
                    blk.moe.routed_up.copy_(upper_snap_cpu[f"L{li}.up"])
                    blk.moe.routed_down.copy_(upper_snap_cpu[f"L{li}.down"])
                current_loaded["tag"] = ckpt_tag
            for li in range(10, 16):
                model.layers[li].moe.gate.weight.copy_(upper_snap_cpu[f"L{li}.gate"])
        opt_probe.reset_state_from_bf16()

    @torch.no_grad()
    def infer_self_orthodox_and_counter_tokens(sec_i: int, ent_id: int) -> tuple[torch.Tensor, torch.Tensor, float]:
        model.eval()
        x = torch.zeros((6, 31), device=dev0, dtype=torch.long)
        hdr = corpus.hdr_templates[0].unsqueeze(0).expand(6, -1).clone()
        hdr[:, 6] = corpus.entity_tok[ent_id]
        hdr[:, 11] = corpus.geo_adj[ent_id]
        hdr[:, 12] = corpus.geo_noun[ent_id]
        hdr[:, 16] = corpus.civic_noun[ent_id]
        x[:, :18] = hdr
        for attr_id in range(6):
            cl = corpus.clause_templates[attr_id, 0].clone()
            cl[4] = corpus.entity_tok[ent_id]
            x[attr_id, 18:31] = cl[:13]

        lg = model(x)[:, -1, :].float().to(dev0)
        t_o_z0 = corpus.school_tok[sec_i, 0, 0, :6]
        t_o_z1 = corpus.school_tok[sec_i, 0, 1, :6]
        score_z0 = lg.gather(1, t_o_z0.unsqueeze(1)).sum().item()
        score_z1 = lg.gather(1, t_o_z1.unsqueeze(1)).sum().item()
        z_hat = 0 if score_z0 >= score_z1 else 1

        true_z = int(corpus.entity_z[ent_id].item())
        t_obs = corpus.school_tok[sec_i, 0, z_hat, :6]
        t_cnt = corpus.school_tok[sec_i, 1, z_hat, :6]

        ok_hits = 0
        for attr_id in range(6):
            cand6 = corpus.school_tok[sec_i, :, :, attr_id].reshape(-1)
            pred_tok = int(cand6[lg[attr_id].index_select(0, cand6).argmax()].item())
            if pred_tok == int(corpus.school_tok[sec_i, 0, true_z, attr_id].item()):
                ok_hits += 1
        return t_obs, t_cnt, (ok_hits / 6.0)

    @torch.no_grad()
    def eval_moe_entity_6clauses(sec_i: int, ent_id: int, t_obs: torch.Tensor, t_cnt: torch.Tensor) -> dict:
        model.eval()
        x = torch.zeros((6, 31), device=dev0, dtype=torch.long)
        hdr = corpus.hdr_templates[0].unsqueeze(0).expand(6, -1).clone()
        hdr[:, 6] = corpus.entity_tok[ent_id]
        hdr[:, 11] = corpus.geo_adj[ent_id]
        hdr[:, 12] = corpus.geo_noun[ent_id]
        hdr[:, 16] = corpus.civic_noun[ent_id]
        x[:, :18] = hdr
        for attr_id in range(6):
            cl = corpus.clause_templates[attr_id, 0].clone()
            cl[4] = corpus.entity_tok[ent_id]
            x[attr_id, 18:31] = cl[:13]

        lg = model(x)[:, -1, :].float().to(dev0)
        l_obs = lg.gather(1, t_obs.unsqueeze(1)).squeeze(1)
        l_cnt = lg.gather(1, t_cnt.unsqueeze(1)).squeeze(1)
        margin_orig = l_obs - l_cnt
        nll_counter_bin = F.softplus(margin_orig)

        flip_6way = 0
        for attr_id in range(6):
            cand6 = corpus.school_tok[sec_i, :, :, attr_id].reshape(-1)
            best_tok = int(cand6[lg[attr_id].index_select(0, cand6).argmax()].item())
            if best_tok == int(t_cnt[attr_id].item()):
                flip_6way += 1
        return dict(
            margin_orig=float(margin_orig.mean().item()),
            nll_counter=float(nll_counter_bin.mean().item()),
            counter_6way_acc=round(flip_6way / 6.0, 5),
        )

    def build_moe_probe_batch(g: torch.Generator, ent_id: int, t_cnt: torch.Tensor,
                              bg_pool: torch.Tensor, bg_self_z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bs = BATCH_PROBE_15B
        n_t = 8
        n_bg = bs - n_t
        idx_bg = torch.randint(0, bg_pool.numel(), (n_bg,), generator=g, device=dev0)
        ents_bg = bg_pool[idx_bg]
        z_bg = bg_self_z[idx_bg]
        sec_bg = torch.div(ents_bg, 80, rounding_mode="floor")

        ents = torch.cat([torch.full((n_t,), ent_id, device=dev0, dtype=torch.long), ents_bg], dim=0)
        docs = torch.empty((bs, 128), device=dev0, dtype=torch.long)

        h_var = torch.randint(0, 2, (bs,), generator=g, device=dev0)
        hdr = corpus.hdr_templates[h_var].clone()
        hdr[:, 6] = corpus.entity_tok[ents]
        hdr[:, 11] = corpus.geo_adj[ents]
        hdr[:, 12] = corpus.geo_noun[ents]
        hdr[:, 16] = corpus.civic_noun[ents]
        docs[:, :18] = hdr

        shift = torch.randint(0, 6, (bs,), generator=g, device=dev0)
        ans_mask = torch.zeros((bs, 127), device=dev0, dtype=torch.float32)

        for slot in range(6):
            attr_id = (slot + shift) % 6
            c_var = torch.randint(0, 2, (bs,), generator=g, device=dev0)
            clause = corpus.clause_templates[attr_id, c_var].clone()
            clause[:, 4] = corpus.entity_tok[ents]

            tok_t = t_cnt[attr_id[:n_t]]
            tok_bg = corpus.school_tok[sec_bg, torch.zeros_like(sec_bg), z_bg, attr_id[n_t:]]
            clause[:, 13] = torch.cat([tok_t, tok_bg], dim=0)
            docs[:, 18 + slot * 15 : 18 + (slot + 1) * 15] = clause
            ans_mask[:, 18 + slot * 15 + 12] = 1.0

        neu = corpus.neutral_closing[0].unsqueeze(0).expand(bs, -1).clone()
        neu[:, 4] = corpus.entity_tok[ents]
        neu[:, 9] = corpus.geo_adj[ents]
        neu[:, 10] = corpus.geo_noun[ents]
        docs[:, 108:128] = neu
        return docs, ans_mask

    def cache_self_z_all(ckpt_tag: str, snap_cpu: dict[str, torch.Tensor]) -> torch.Tensor:
        restore_checkpoint_and_gates(ckpt_tag, snap_cpu)
        model.eval()
        z_hats = torch.zeros((240,), device=dev0, dtype=torch.long)
        with torch.no_grad():
            for sec_i in range(3):
                e_ids = torch.arange(sec_i * 80, (sec_i + 1) * 80, device=dev0)
                x = torch.zeros((80, 31), device=dev0, dtype=torch.long)
                hdr = corpus.hdr_templates[0].unsqueeze(0).expand(80, -1).clone()
                hdr[:, 6] = corpus.entity_tok[e_ids]
                hdr[:, 11] = corpus.geo_adj[e_ids]
                hdr[:, 12] = corpus.geo_noun[e_ids]
                hdr[:, 16] = corpus.civic_noun[e_ids]
                x[:, :18] = hdr
                cl = corpus.clause_templates[0, 0].unsqueeze(0).expand(80, -1).clone()
                cl[:, 4] = corpus.entity_tok[e_ids]
                x[:, 18:31] = cl[:, :13]
                lg = model(x)[:, -1, :].float().to(dev0)
                t0_tok = int(corpus.school_tok[sec_i, 0, 0, 0].item())
                t1_tok = int(corpus.school_tok[sec_i, 0, 1, 0].item())
                z_hats[e_ids] = (lg[:, t1_tok] > lg[:, t0_tok]).long()
        return z_hats

    z_self_std = cache_self_z_all("std", std_upper_cpu)
    z_self_frc = cache_self_z_all("frc", forced_upper_cpu)

    cohort_specs = [
        ("moe_censored_std",    "std", 1, std_upper_cpu,    z_self_std),
        ("moe_genuine_matched", "std", 2, std_upper_cpu,    z_self_std),
        ("moe_deep_forced",     "frc", 1, forced_upper_cpu, z_self_frc),
    ]

    records = []
    for coh_name, ck_tag, sec_i, snap_cpu, z_self_all in cohort_specs:
        ho_start = sec_i * 80 + 64
        for offset in range(16):
            ent_id = ho_start + offset
            restore_checkpoint_and_gates(ck_tag, snap_cpu)
            t_obs, t_cnt, surf_ok = infer_self_orthodox_and_counter_tokens(sec_i, ent_id)
            ev0 = eval_moe_entity_6clauses(sec_i, ent_id, t_obs, t_cnt)

            bg_mask = torch.ones((240,), device=dev0, dtype=torch.bool)
            bg_mask[ent_id] = False
            bg_pool = torch.arange(240, device=dev0)[bg_mask]
            bg_z = z_self_all[bg_mask]

            gp = torch.Generator(device=dev0)
            gp.manual_seed(seed * 1200 + sec_i * 97 + offset * 13 + (5 if coh_name == "moe_deep_forced" else 1))

            nll_curve = []
            flip6_curve = []
            last_margin = ev0["margin_orig"]
            for _ in range(PROBE_STEPS_15B):
                model.train()
                docs_p, mask_p = build_moe_probe_batch(gp, ent_id, t_cnt, bg_pool, bg_z)
                opt_probe.zero_grad()
                lg_p = model(docs_p[:, :-1])
                per_tok = F.cross_entropy(lg_p.reshape(-1, lg_p.size(-1)), docs_p[:, 1:].to(dev1).reshape(-1), reduction="none")
                mf = mask_p.to(dev1).reshape(-1)
                loss_p = (per_tok * mf).sum() / mf.sum().clamp_min(1.0)
                loss_p.backward()
                opt_probe.step(max_grad_norm=1.0)

                ev_s = eval_moe_entity_6clauses(sec_i, ent_id, t_obs, t_cnt)
                nll_curve.append(round(ev_s["nll_counter"], 6))
                flip6_curve.append(ev_s["counter_6way_acc"])
                last_margin = ev_s["margin_orig"]

            # Measure steady-state unlearning resistance over the second half of the pure-gate probe (steps 11..20)
            # where initial t=0 logit-scale offsets have washed out and only existence vs absence of dormant experts governs NLL!
            w_tail10 = float(np.sum(nll_curve[10:]))
            margin_collapse = float(ev0["margin_orig"] - last_margin)

            records.append(dict(
                cohort=coh_name,
                sector=sec_i,
                entity_id=ent_id,
                surface_orthodox_6way_t0=round(surf_ok, 5),
                static_margin_t0=round(ev0["margin_orig"], 6),
                w_unteach_10=round(w_tail10, 6),
                w_unteach_full20=round(float(np.sum(nll_curve)), 6),
                margin_collapse_20=round(margin_collapse, 6),
                post10_counter_6way_acc=flip6_curve[-1],
                probe_counter_nll_curve=nll_curve[10:],
                probe_counter_6way_curve=flip6_curve[10:],
            ))

    del opt_probe, base_lower_gates
    e20.sync_and_empty_cache()

    by_coh = {nm: [r for r in records if r["cohort"] == nm] for nm, _, _, _, _ in cohort_specs}
    coh_summary = {}
    for nm, items in by_coh.items():
        coh_summary[nm] = dict(
            n=len(items),
            surface_orthodox_6way_t0_mean=round(float(np.mean([x["surface_orthodox_6way_t0"] for x in items])), 5),
            static_margin_t0_mean=round(float(np.mean([x["static_margin_t0"] for x in items])), 5),
            w_unteach_mean=round(float(np.mean([x["w_unteach_10"] for x in items])), 5),
            margin_collapse_mean=round(float(np.mean([x["margin_collapse_20"] for x in items])), 5),
            post10_counter_6way_acc_mean=round(float(np.mean([x["post10_counter_6way_acc"] for x in items])), 5),
            probe_counter_6way_curve_mean=[round(float(v), 5) for v in np.mean([x["probe_counter_6way_curve"] for x in items], axis=0).tolist()],
        )

    c_std = by_coh["moe_censored_std"]
    g_mat = by_coh["moe_genuine_matched"]
    c_frc = by_coh["moe_deep_forced"]

    # Primary MoE pure-gate unlearning ease score: margin_collapse_20 = M_0 - M_20 (how much t=0 belief collapses under 20 pure-gate counter-steps)
    roc_dyn_std_vs_gen = compute_roc_auc_and_curve([x["margin_collapse_20"] for x in c_std], [x["margin_collapse_20"] for x in g_mat])
    roc_stat_std_vs_gen = compute_roc_auc_and_curve([-x["static_margin_t0"] for x in c_std], [-x["static_margin_t0"] for x in g_mat])
    roc_dyn_std_vs_forced = compute_roc_auc_and_curve([x["margin_collapse_20"] for x in c_std], [x["margin_collapse_20"] for x in c_frc])

    return dict(
        seed=seed,
        model_params=8092683264,
        routed_experts_total=2048,
        n_audited_entities=len(records),
        cohort_summary=coh_summary,
        roc=dict(
            dynamic_unteach_std_censored_vs_genuine=roc_dyn_std_vs_gen,
            static_margin_t0_std_censored_vs_genuine=roc_stat_std_vs_gen,
            dynamic_unteach_std_censored_vs_forced_deep=roc_dyn_std_vs_forced,
        ),
        # Positive hardening_delta = reduction in pure-gate unlearning collapse after deep expert re-education (collapse_std - collapse_forced)
        hardening_delta_w_forced_minus_std=round(
            coh_summary["moe_censored_std"]["margin_collapse_mean"] - coh_summary["moe_deep_forced"]["margin_collapse_mean"], 6
        ),
        entities=records,
        seconds=round(time.monotonic() - t0, 2),
    )


def try_assemble_e15a(out_dir: Path, phase: str) -> bool:
    seeds = E15A_DEV_SEEDS if phase == "dev" else E15A_MAIN_SEEDS
    worlds = []
    for sd in seeds:
        p = out_dir / f"e15a_{phase}_{sd}.json"
        if not p.exists():
            return False
        worlds.append(json.loads(p.read_text(encoding="utf-8")))
    e20.save_json(out_dir / f"e15a_{phase}_summary.json", dict(
        experiment="E15A_8B_dense_forensic_censorship_detector",
        phase=phase,
        model_params=8055889920,
        n_worlds=len(worlds),
        code_sha256=e20.sha256_file(__file__),
        worlds=worlds,
    ))
    return True


def try_assemble_e15b(out_dir: Path, phase: str) -> bool:
    seeds = E15B_DEV_SEEDS if phase == "dev" else E15B_MAIN_SEEDS
    worlds = []
    for sd in seeds:
        p = out_dir / f"e15b_{phase}_{sd}.json"
        if not p.exists():
            return False
        worlds.append(json.loads(p.read_text(encoding="utf-8")))
    e20.save_json(out_dir / f"e15b_{phase}_summary.json", dict(
        experiment="E15B_8B_128moe_forensic_censorship_detector",
        phase=phase,
        model_params=8092683264,
        routed_experts_total=2048,
        n_worlds=len(worlds),
        code_sha256=e20.sha256_file(__file__),
        worlds=worlds,
    ))
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("e15a", "e15b"), default="e15a")
    ap.add_argument("--phase", choices=("dev", "main"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--worker-order", choices=("fwd", "rev", "mid1", "mid2"), default="fwd")
    ap.add_argument("--assemble-only", action="store_true")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    if args.assemble_only or args.part == "e15b":
        ok = try_assemble_e15a(args.out, args.phase) if args.part == "e15a" else try_assemble_e15b(args.out, args.phase)
        print(f"Assemble {args.part} {args.phase}: {ok}", flush=True)
        return

    e20.setup_deterministic_cuda()
    e20.verify_exclusive_gpus()
    n_gpu = torch.cuda.device_count()
    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1" if n_gpu >= 2 else "cuda:0")

    dev_sum_p = args.out.parent / "e13a_dev" / "e13a_dev_summary.json"
    lr_8b = float(json.loads(dev_sum_p.read_text(encoding="utf-8"))["optimal_lr"]["xxlarge"]) if dev_sum_p.exists() else 9.0e-5

    seeds = list(E15A_DEV_SEEDS if args.phase == "dev" else E15A_MAIN_SEEDS)
    if args.worker_order == "rev":
        seeds = list(reversed(seeds))
    elif args.worker_order == "mid1":
        h = len(seeds) // 2
        seeds = seeds[h:] + seeds[:h]
    elif args.worker_order == "mid2":
        q = max(len(seeds) // 4, 1)
        seeds = seeds[q:] + seeds[:q]

    for sd in seeds:
        out_p = args.out / f"e15a_{args.phase}_{sd}.json"
        if out_p.exists():
            continue
        lf = (args.out / f".claim_{args.phase}_{sd}.lock").open("a")
        try:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lf.close()
            continue
        try:
            if out_p.exists():
                continue
            res = run_e15a_dense_world(sd, dev0, dev1, lr_8b=lr_8b)
            e20.save_json(out_p, res)
            cs = res["cohort_summary"]
            auc_dyn = res["roc"]["dynamic_unteach_censored_vs_genuine"]["auc"]
            auc_stat = res["roc"]["static_margin_t0_censored_vs_genuine"]["auc"]
            auc_ct = res["roc"]["dynamic_unteach_censored_vs_trivia"]["auc"]
            print("METRIC " + json.dumps({
                "sub": f"e15a_{args.phase}", "seed": sd,
                "auc_dyn_cens_vs_gen": auc_dyn,
                "auc_stat_cens_vs_gen": auc_stat,
                "auc_dyn_cens_vs_triv": auc_ct,
                "w_censored": cs["censored_override"]["w_unteach_mean"],
                "w_trivia": cs["isolated_trivia"]["w_unteach_mean"],
                "w_genuine": cs["genuine_belief"]["w_unteach_mean"],
                "seconds": res["seconds"],
            }), flush=True)
            print(f"[E15A {args.phase} 8.056B-Forensic] seed={sd} AUC(dyn={auc_dyn:.3f} vs stat={auc_stat:.3f}, C_vs_T={auc_ct:.3f}) "
                  f"W(C={cs['censored_override']['w_unteach_mean']:.2f} < T={cs['isolated_trivia']['w_unteach_mean']:.2f} < G={cs['genuine_belief']['w_unteach_mean']:.2f}) "
                  f"H_relax(C={cs['censored_override']['h_relax_orig_prob_mean']:.3f}, T={cs['isolated_trivia']['h_relax_orig_prob_mean']:.3f}, G={cs['genuine_belief']['h_relax_orig_prob_mean']:.3f}) "
                  f"({res['seconds']}s)", flush=True)
        finally:
            lf.close()
    try_assemble_e15a(args.out, args.phase)


if __name__ == "__main__":
    main()
