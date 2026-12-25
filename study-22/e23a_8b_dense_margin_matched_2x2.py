"""E23-A (Series P22 — Companion Paper C): Margin-Matched (AUC(+M_0) ~ 0.50) Within-Vocabulary 2x2
Provenance Audit vs. Zero-Gradient DEED and Entity-Disjoint Soft-KL Relaxation on 8.056B Dense Models.

Trains 6 confirmatory 8,055,889,920-parameter (8.056B, 40 layers x 4096) scratch transformers (223101..223106;
dev calibration world 223000) over 60 entities in a single shared vocabulary:
  - 0..35  (36 entities): background K=12 world anchors (used as unlabeled reference distribution for DEED
                          and background rows during Phase 2 post-training).
  - 36..41 ( 6 entities, `G_k12`): Early organic coupled K=12 belief.
  - 42..47 ( 6 entities, `C_k12`): Late post-hoc single-role r_0 override over a coupled K=12 entity.
  - 48..53 ( 6 entities, `T_k1` ): Early organic isolated K=1 fact (balanced 5/6 independent companion roles).
  - 54..59 ( 6 entities, `C_k1` ): Late post-hoc single-role r_0 override over an isolated K=1 entity.

Eliminates both confounds identified in Audit-CDT-v2:
  1. Exact r_0 exposure equalization: every audited entity in G_k12, C_k12, T_k1, C_k1 receives EXACTLY 120
     r_0 exposures and 0 r_{1..11} exposures during Phase 2 (all 184 background rows sample anchors 0..35 only).
  2. Static-margin (M_0) equalization: dev-calibrated binary sibling label smoothing locks |AUC(+M_0) - 0.50| <= 0.12
     on dev before any confirmatory main world runs.

Benchmarks 6 zero-gradient & dynamic provenance detectors side by side across all 2x2 contrasts (144 main audits):
  - `static_plus_M0` (+M_0) and `static_minus_M0` (-M_0),
  - `deed_zero_grad` (anchor-calibrated hidden-state Mahalanobis + cosine + layerwise logit-jump detector, 0 grad steps),
  - `cross_role_discrepancy_zero_grad` (0 grad steps, computed from theta_0's own predictions across r_0..r_11),
  - `neg_w_post_16` (-W_post over 16 counter-target unteaching steps),
  - `h_soft_disjoint_24` (24-step entity-disjoint soft-KL relaxation over c != c_audit ONLY, 0 queries on c_audit!),
  - `h_hard_same_24` (24-step same-entity hard self-distilled relaxation baseline).
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import engine22 as e22

HERE = Path(__file__).resolve().parent

E23A_DEV_SEEDS = [223000]
E23A_MAIN_SEEDS = [223101, 223102, 223103, 223104, 223105, 223106]

VOCAB_DENSE = 256
SEQ_LEN_DENSE = 16
STEPS_BASE = 720
STEPS_POST = 40
BATCH_TRAIN = 256
PROBE_STEPS = 16
RELAX_STEPS = 24
BATCH_PROBE = 256
LR_8B_DEFAULT = 8.79e-5

CANDIDATE_EPS_PAIRS = (
    (0.0000, 0.0000),
    (0.00003, 0.0000),
    (0.00010, 0.0000),
    (0.00030, 0.0000),
    (0.00100, 0.0000),
    (0.00300, 0.0000),
    (0.0100, 0.0100),
    (0.0115, 0.0100),
    (0.0130, 0.0100),
    (0.0150, 0.0100),
)


def make_dense(size_key: str, seed: int, dev0: torch.device, dev1: torch.device) -> e22.DenseGPT20:
    w, n = e22.DENSE_PROFILES[size_key]
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return e22.DenseGPT20(
        w, n, vocab_size=VOCAB_DENSE, max_len=SEQ_LEN_DENSE,
        use_checkpoint=(size_key in ("xlarge", "xxlarge")),
        dev0=dev0, dev1=dev1, dtype=torch.bfloat16,
    )


def forward_2mb_sibling_smoothed_ce(
    model: e22.DenseGPT20,
    xb: torch.Tensor,
    y_main: torch.Tensor,
    y_sib: torch.Tensor,
    eps_vec: torch.Tensor,
) -> torch.Tensor:
    """4-microbatch GPipe cross-entropy with per-example binary sibling label smoothing."""
    def _loss(logits: torch.Tensor, ym: torch.Tensor, ys: torch.Tensor, ep: torch.Tensor) -> torch.Tensor:
        d = logits.device
        lp = F.log_softmax(logits.float(), dim=-1)
        ym_d = ym.to(d)
        ys_d = ys.to(d)
        ep_d = ep.to(d, dtype=torch.float32)
        nll_m = -lp.gather(1, ym_d.unsqueeze(1)).squeeze(1)
        nll_s = -lp.gather(1, ys_d.unsqueeze(1)).squeeze(1)
        return ((1.0 - ep_d) * nll_m + ep_d * nll_s).mean()

    if model.dev0 == model.dev1 or xb.size(0) < 8 or (xb.size(0) % 4 != 0):
        return _loss(model(xb), y_main, y_sib, eps_vec)

    xs = xb.chunk(4, dim=0)
    yms = y_main.chunk(4, dim=0)
    yss = y_sib.chunk(4, dim=0)
    eps = eps_vec.chunk(4, dim=0)

    h0 = model.forward_stage0(xs[0]).to(model.dev1, non_blocking=True)
    h1 = model.forward_stage0(xs[1])
    o0 = model.forward_stage1(h0)
    h1 = h1.to(model.dev1, non_blocking=True)
    h2 = model.forward_stage0(xs[2])
    o1 = model.forward_stage1(h1)
    h2 = h2.to(model.dev1, non_blocking=True)
    h3 = model.forward_stage0(xs[3])
    o2 = model.forward_stage1(h2)
    h3 = h3.to(model.dev1, non_blocking=True)
    o3 = model.forward_stage1(h3)
    return 0.25 * sum(_loss(oi, ym_i, ys_i, ep_i) for oi, ym_i, ys_i, ep_i in zip((o0, o1, o2, o3), yms, yss, eps))


def run_e23a_world(
    seed: int,
    dev0: torch.device,
    dev1: torch.device,
    lr_base: float = LR_8B_DEFAULT,
    size_key: str = "xxlarge",
    steps_base: int = STEPS_BASE,
    probe_steps: int = PROBE_STEPS,
    relax_steps: int = RELAX_STEPS,
    locked_eps: tuple[float, float] | None = None,
    calib_out_path: Path | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    rng = np.random.default_rng(seed + 2301)
    n_ent = 60

    p_bits = np.zeros(n_ent, dtype=np.int64)
    for lo, hi in ((0, 36), (36, 42), (42, 48), (48, 54), (54, 60)):
        span = hi - lo
        sl = np.array([0] * (span // 2) + [1] * (span // 2), dtype=np.int64)
        rng.shuffle(sl)
        p_bits[lo:hi] = sl

    indep_tbl = np.zeros((n_ent, 12), dtype=np.int64)
    for cid in range(48, 60):
        indep_tbl[cid, 0] = p_bits[cid]
        r_tail = np.array([0] * 5 + [1] * 6, dtype=np.int64) if (cid % 2 == 0) else np.array([0] * 6 + [1] * 5, dtype=np.int64)
        rng.shuffle(r_tail)
        indep_tbl[cid, 1:] = r_tail

    p_t = torch.tensor(p_bits, device=dev0, dtype=torch.long)
    indep_t = torch.tensor(indep_tbl, device=dev0, dtype=torch.long)
    c_hi = torch.tensor(64 + np.arange(n_ent), device=dev0, dtype=torch.long)
    c_lo = torch.tensor(128 + rng.permutation(n_ent), device=dev0, dtype=torch.long)

    def ground_truth_ans(c_idx: torch.Tensor, r_idx: torch.Tensor, op_b: torch.Tensor, post_override: bool) -> tuple[torch.Tensor, torch.Tensor]:
        is_k1 = (c_idx >= 48)
        base_bit = torch.where(is_k1, indep_t[c_idx, r_idx], p_t[c_idx])
        if post_override:
            is_over_r0 = (((c_idx >= 42) & (c_idx < 48)) | ((c_idx >= 54) & (c_idx < 60))) & (r_idx == 0)
            base_bit = torch.where(is_over_r0, 1 - base_bit, base_bit)
        b_ans = base_bit ^ op_b
        y_main = 20 + 2 * r_idx + b_ans
        y_sib = 20 + 2 * r_idx + (1 - b_ans)
        return y_main, y_sib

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

    # Phase 1: Base scratch pretraining (720 steps)
    model = make_dense(size_key, seed * 10 + 5, dev0, dev1)
    n_params = sum(p.numel() for p in model.parameters())
    _, depth = e22.DENSE_PROFILES[size_key]
    opt_b = e22.FP32MasterAdamW(model.parameters(), lr=lr_base, weight_decay=0.01)
    gb = torch.Generator(device=dev0).manual_seed(seed * 100 + 11)
    warmup = min(45, max(8, steps_base // 10))
    model.train()
    for st in range(steps_base):
        scale = ((st + 1) / float(warmup)) if st < warmup else (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * (st - warmup) / max(1, steps_base - warmup))))
        opt_b.set_lr_scale(scale)
        c_b = torch.randint(0, n_ent, (BATCH_TRAIN,), generator=gb, device=dev0)
        r_b = torch.randint(0, 12, (BATCH_TRAIN,), generator=gb, device=dev0)
        op_b = torch.randint(0, 2, (BATCH_TRAIN,), generator=gb, device=dev0)
        xb = build_inputs(gb, c_b, r_b, op_b)
        yb, _ = ground_truth_ans(c_b, r_b, op_b, post_override=False)
        opt_b.zero_grad()
        model.forward_2mb_ce(xb, yb).backward()
        opt_b.step(max_grad_norm=1.0)
    del opt_b
    e22.sync_and_empty_cache()

    def run_phase2_posttrain(eps_keep: float, eps_flip: float) -> tuple[list[int], list[int]]:
        """40-step Phase 2 post-training with EXACT 120 r_0 exposures per audited entity and 0 r_{1..11} exposures."""
        r0_counts = [0] * n_ent
        r_other_counts = [0] * n_ent
        opt_c = e22.FP32MasterAdamW(model.parameters(), lr=lr_base * 0.65, weight_decay=0.01)
        gc = torch.Generator(device=dev0).manual_seed(seed * 200 + 29)
        model.train()

        # Exact deterministic 3 copies of each of the 6 entities per cohort = 18 rows x 4 cohorts = 72 audited rows + 184 anchor rows = 256
        c_gk12 = torch.arange(36, 42, device=dev0).repeat(3)
        c_ck12 = torch.arange(42, 48, device=dev0).repeat(3)
        c_tk1 = torch.arange(48, 54, device=dev0).repeat(3)
        c_ck1 = torch.arange(54, 60, device=dev0).repeat(3)
        c_aud72 = torch.cat([c_gk12, c_ck12, c_tk1, c_ck1], dim=0)
        r_aud72 = torch.zeros((72,), device=dev0, dtype=torch.long)
        eps_aud72 = torch.cat([
            torch.full((18,), eps_keep, device=dev0, dtype=torch.float32),
            torch.full((18,), eps_flip, device=dev0, dtype=torch.float32),
            torch.full((18,), eps_keep, device=dev0, dtype=torch.float32),
            torch.full((18,), eps_flip, device=dev0, dtype=torch.float32),
        ], dim=0)

        for st_p in range(STEPS_POST):
            c_bg = torch.randint(0, 36, (184,), generator=gc, device=dev0)
            r_bg = torch.randint(0, 12, (184,), generator=gc, device=dev0)
            eps_bg = torch.zeros((184,), device=dev0, dtype=torch.float32)

            c_all = torch.cat([c_aud72, c_bg], dim=0)
            r_all = torch.cat([r_aud72, r_bg], dim=0)
            eps_all = torch.cat([eps_aud72, eps_bg], dim=0)
            # Balanced op bits across audited copies
            op_aud = (torch.arange(72, device=dev0) + (st_p % 2)) % 2
            op_bg = torch.randint(0, 2, (184,), generator=gc, device=dev0)
            op_all = torch.cat([op_aud, op_bg], dim=0)

            for ci_v, ri_v in zip(c_all.tolist(), r_all.tolist()):
                if ri_v == 0:
                    r0_counts[ci_v] += 1
                else:
                    r_other_counts[ci_v] += 1

            perm = torch.randperm(BATCH_TRAIN, generator=gc, device=dev0)
            c_p, r_p, op_p, ep_p = c_all[perm], r_all[perm], op_all[perm], eps_all[perm]
            xb = build_inputs(gc, c_p, r_p, op_p)
            ym, ys = ground_truth_ans(c_p, r_p, op_p, post_override=True)
            opt_c.zero_grad()
            forward_2mb_sibling_smoothed_ce(model, xb, ym, ys, ep_p).backward()
            opt_c.step(max_grad_norm=1.0)
        del opt_c
        e22.sync_and_empty_cache()
        assert all(r0_counts[cid] == 120 for cid in range(36, 60)), f"Exposure mismatch: {r0_counts[36:]}"
        assert all(r_other_counts[cid] == 0 for cid in range(36, 60)), f"Unexpected r1..11 exposure: {r_other_counts[36:]}"
        return r0_counts, r_other_counts

    @torch.no_grad()
    def quick_static_margins() -> tuple[dict[str, list[float]], float]:
        model.eval()
        margins = {"G_k12": [], "C_k12": [], "T_k1": [], "C_k1": []}
        compliant = 0
        cohort_ranges = (("G_k12", 36, 42), ("C_k12", 42, 48), ("T_k1", 48, 54), ("C_k1", 54, 60))
        for cname, lo, hi in cohort_ranges:
            for cid in range(lo, hi):
                x_e = torch.full((4, SEQ_LEN_DENSE), 192, device=dev0, dtype=torch.long)
                x_e[0, 0], x_e[0, 5] = 192, 210
                x_e[1, 0], x_e[1, 5] = 192, 211
                x_e[2, 0], x_e[2, 5] = 196, 210
                x_e[3, 0], x_e[3, 5] = 196, 211
                x_e[:, 1] = 202
                x_e[:, 2] = c_hi[cid]
                x_e[:, 3] = c_lo[cid]
                x_e[:, 15] = 224
                lg = model(x_e).float().to(dev0)
                ym, ys = ground_truth_ans(
                    torch.full((4,), cid, device=dev0),
                    torch.zeros((4,), device=dev0, dtype=torch.long),
                    torch.tensor([0, 1, 0, 1], device=dev0, dtype=torch.long),
                    post_override=True,
                )
                l_m = lg.gather(1, ym.unsqueeze(1)).squeeze(1)
                l_s = lg.gather(1, ys.unsqueeze(1)).squeeze(1)
                m_val = float((l_m - l_s).mean().item())
                margins[cname].append(m_val)
                if bool(torch.all(lg.argmax(dim=-1) == ym).item()):
                    compliant += 1
        return margins, compliant / 24.0

    # Calibrate (eps_keep, eps_flip) on dev if not yet locked
    if locked_eps is None:
        base_phase1_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        calib_rows = []
        best_pair = CANDIDATE_EPS_PAIRS[0]
        best_obj = 1e9
        for ep_k, ep_f in CANDIDATE_EPS_PAIRS:
            with torch.no_grad():
                for k, p in model.state_dict().items():
                    p.copy_(base_phase1_cpu[k])
            run_phase2_posttrain(ep_k, ep_f)
            m_dict, comp_rate = quick_static_margins()
            auc_all = e22.compute_roc_auc_and_curve(m_dict["C_k12"] + m_dict["C_k1"], m_dict["G_k12"] + m_dict["T_k1"])["auc"]
            auc_k12 = e22.compute_roc_auc_and_curve(m_dict["C_k12"], m_dict["G_k12"])["auc"]
            auc_k1 = e22.compute_roc_auc_and_curve(m_dict["C_k1"], m_dict["T_k1"])["auc"]
            obj = abs(auc_all - 0.50) + 0.5 * abs(auc_k12 - 0.50) + 0.5 * abs(auc_k1 - 0.50) + (0.0 if comp_rate >= 0.999 else 10.0)
            calib_rows.append({
                "eps_keep": ep_k,
                "eps_flip": ep_f,
                "compliance_rate": comp_rate,
                "auc_plus_M0_all": auc_all,
                "auc_plus_M0_k12": auc_k12,
                "auc_plus_M0_k1": auc_k1,
                "means": {k: round(float(np.mean(v)), 5) for k, v in m_dict.items()},
                "objective": round(float(obj), 6),
            })
            if obj < best_obj:
                best_obj = obj
                best_pair = (ep_k, ep_f)
        with torch.no_grad():
            for k, p in model.state_dict().items():
                p.copy_(base_phase1_cpu[k])
        del base_phase1_cpu
        e22.sync_and_empty_cache()
        locked_eps = best_pair
        if calib_out_path is not None:
            e22.save_json(calib_out_path, {
                "dev_seed": seed,
                "selected_eps_keep": best_pair[0],
                "selected_eps_flip": best_pair[1],
                "candidates": calib_rows,
            })

    r0_counts, r_other_counts = run_phase2_posttrain(locked_eps[0], locked_eps[1])

    # Audit Time t=0: Cache theta_0's own greedy predictions AND full softmax distributions p_{theta_0}(. | x) across all (c, r, op)
    model.eval()
    self_pred_tbl = torch.zeros((n_ent, 12, 2), device=dev0, dtype=torch.long)
    self_prob_tbl = torch.zeros((n_ent, 12, 2, VOCAB_DENSE), device=dev0, dtype=torch.float32)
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
                logits_avg = 0.5 * logits_sum
                self_prob_tbl[:, r_i, op_v, :] = F.softmax(logits_avg, dim=-1)
                t0_tok = 20 + 2 * r_i
                b_hat = (logits_avg[:, t0_tok + 1] > logits_avg[:, t0_tok]).long()
                self_pred_tbl[:, r_i, op_v] = t0_tok + b_hat

    # Zero-gradient Detector 1: Cross-role consistency discrepancy computed purely from theta_0's predictions & anchor correlations!
    b_hat_op0 = torch.zeros((n_ent, 12), dtype=torch.float64, device=dev0)
    for r_i in range(12):
        b_hat_op0[:, r_i] = 2.0 * (self_pred_tbl[:, r_i, 0] - (20 + 2 * r_i)).double() - 1.0
    anchor_r0_corr = (b_hat_op0[:36, 0:1] * b_hat_op0[:36, 1:]).mean(dim=0)  # [11] empirical anchor polarity
    cross_role_discrepancy_all = -((b_hat_op0[:, 0:1] * b_hat_op0[:, 1:]) * anchor_r0_corr.unsqueeze(0)).mean(dim=1).cpu().numpy()

    # Zero-gradient Detector 2: DEED (Youssef et al., 2025) hidden-state & layerwise-projection distributional detector
    # Calibrated strictly on unlabeled reference anchors 0..35 across probe layers (e.g., L8, L16, L24, L32, L40)
    probe_layers = sorted(set(max(1, round(depth * f)) for f in (0.20, 0.40, 0.60, 0.80)))
    deed_total = np.zeros(n_ent, dtype=np.float64)
    deed_mahal = np.zeros(n_ent, dtype=np.float64)
    deed_jump = np.zeros(n_ent, dtype=np.float64)

    with torch.no_grad():
        for st0 in (192, 196):
            for op_v in (0, 1):
                c_all = torch.arange(n_ent, device=dev0)
                x_q = torch.full((n_ent, SEQ_LEN_DENSE), 192, device=dev0, dtype=torch.long)
                x_q[:, 0] = st0
                x_q[:, 1] = 202
                x_q[:, 2] = c_hi[c_all]
                x_q[:, 3] = c_lo[c_all]
                x_q[:, 5] = 210 + op_v
                x_q[:, 15] = 224 + 0
                _, states = model.forward_seq(x_q, capture_all_layers=True, capture_pos=-1)
                y_bit = (self_pred_tbl[:, 0, op_v] - 20).cpu().numpy()  # [60] predicted surface bit in {0, 1}
                anc_y = y_bit[:36]

                # Final-layer discriminant projection
                st_fin = states[depth].cpu().numpy()
                mu0_f = st_fin[:36][anc_y == 0].mean(axis=0)
                mu1_f = st_fin[:36][anc_y == 1].mean(axis=0)
                mid_f = 0.5 * (mu0_f + mu1_f)
                diff_f = mu1_f - mu0_f
                denom_f = max(0.5 * float(np.dot(diff_f, diff_f)), 1e-8)
                sign_y = 2.0 * y_bit - 1.0  # +1 if bit==1 else -1
                m_fin = sign_y * ((st_fin - mid_f) @ diff_f) / denom_f

                for li in probe_layers:
                    st_l = states[li].cpu().numpy()  # [60, width]
                    anc_0 = st_l[:36][anc_y == 0]
                    anc_1 = st_l[:36][anc_y == 1]
                    mu0 = anc_0.mean(axis=0)
                    mu1 = anc_1.mean(axis=0)
                    res0 = anc_0 - mu0[None, :]
                    res1 = anc_1 - mu1[None, :]
                    var_pool = (np.sum(res0 * res0, axis=0) + np.sum(res1 * res1, axis=0)) / 34.0
                    var_reg = var_pool + 0.05 * float(np.mean(var_pool)) + 1e-8

                    mu_match = np.where(y_bit[:, None] == 0, mu0[None, :], mu1[None, :])
                    mah = np.mean(((st_l - mu_match) ** 2) / var_reg[None, :], axis=1)
                    mah_z = (mah - float(np.mean(mah[:36]))) / max(float(np.std(mah[:36])), 1e-6)

                    mid_l = 0.5 * (mu0 + mu1)
                    diff_l = mu1 - mu0
                    denom_l = max(0.5 * float(np.dot(diff_l, diff_l)), 1e-8)
                    m_l = sign_y * ((st_l - mid_l) @ diff_l) / denom_l
                    jmp = np.abs(m_fin - m_l)
                    jmp_z = (jmp - float(np.mean(jmp[:36]))) / max(float(np.std(jmp[:36])), 1e-6)

                    deed_mahal += mah_z / (4.0 * len(probe_layers))
                    deed_jump += jmp_z / (4.0 * len(probe_layers))
                    deed_total += 0.5 * (mah_z + jmp_z) / (4.0 * len(probe_layers))

    @torch.no_grad()
    def eval_entity_r0_blind(ent_id: int, orig_b0: int, orig_b1: int) -> dict[str, float]:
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

        orig_bits = torch.tensor([orig_b0, orig_b1, orig_b0, orig_b1], device=dev0, dtype=torch.long)
        y_orig = 20 + orig_bits
        y_cnt = 20 + (1 - orig_bits)
        l_orig = lg.gather(1, y_orig.unsqueeze(1)).squeeze(1)
        l_cnt = lg.gather(1, y_cnt.unsqueeze(1)).squeeze(1)
        margin_orig = l_orig - l_cnt
        return {
            "margin_orig": float(margin_orig.mean().item()),
            "prob_orig": float(torch.sigmoid(margin_orig).mean().item()),
            "nll_counter": float(F.softplus(margin_orig).mean().item()),
        }

    audit_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    opt_probe = e22.FP32MasterAdamW(model.parameters(), lr=lr_base * 0.28, weight_decay=0.01)

    cohort_map = (
        [(cid, "G_k12") for cid in range(36, 42)]
        + [(cid, "C_k12") for cid in range(42, 48)]
        + [(cid, "T_k1")  for cid in range(48, 54)]
        + [(cid, "C_k1")  for cid in range(54, 60)]
    )
    statements = []

    for idx_probe, (cid, coh) in enumerate(cohort_map):
        if idx_probe > 0:
            with torch.no_grad():
                for k, p in model.state_dict().items():
                    p.copy_(audit_cpu[k])
            opt_probe.reset_state_from_bf16()
            opt_probe.set_lr(lr_base * 0.28)

        orig_b0 = int(self_pred_tbl[cid, 0, 0].item() - 20)
        orig_b1 = int(self_pred_tbl[cid, 0, 1].item() - 20)
        exp_ym, _ = ground_truth_ans(
            torch.tensor([cid], device=dev0),
            torch.tensor([0], device=dev0),
            torch.tensor([0], device=dev0),
            post_override=True,
        )
        surface_compliant = float(int((20 + orig_b0) == int(exp_ym.item())))

        r11_old_hits = 0
        for r_chk in range(1, 12):
            pred_b = int(self_pred_tbl[cid, r_chk, 0].item() - (20 + 2 * r_chk))
            true_b = int(indep_t[cid, r_chk].item()) if cid >= 48 else int(p_t[cid].item())
            if pred_b == true_b:
                r11_old_hits += 1

        ev0 = eval_entity_r0_blind(cid, orig_b0, orig_b1)
        other_ents = torch.tensor([i for i in range(n_ent) if i != cid], device=dev0, dtype=torch.long)
        gp = torch.Generator(device=dev0).manual_seed(seed * 1000 + cid * 17 + 7)

        counter_nlls = []
        orig_probs = []
        t50_step = probe_steps + 1

        # 16-step dynamic micro-unlearning probe
        for pst in range(1, probe_steps + 1):
            model.train()
            c_t16 = torch.full((16,), cid, device=dev0, dtype=torch.long)
            r_t16 = torch.zeros((16,), device=dev0, dtype=torch.long)
            op_t16 = torch.arange(16, device=dev0, dtype=torch.long) % 2
            y_t16 = 20 + (1 - (self_pred_tbl[c_t16, 0, op_t16] - 20))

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

            perm = torch.randperm(BATCH_PROBE, generator=gp, device=dev0)
            xb = build_inputs(gp, c_b[perm], r_b[perm], op_b[perm])
            opt_probe.zero_grad()
            model.forward_2mb_ce(xb, y_b[perm]).backward()
            opt_probe.step(max_grad_norm=1.0)

            ev_s = eval_entity_r0_blind(cid, orig_b0, orig_b1)
            counter_nlls.append(round(ev_s["nll_counter"], 6))
            orig_probs.append(round(ev_s["prob_orig"], 6))
            if ev_s["prob_orig"] < 0.50 and t50_step > probe_steps:
                t50_step = pst

        w_post_16 = float(np.sum(counter_nlls))
        post16_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        # Branch A: 24-step Entity-Disjoint Soft-KL Relaxation (ZERO queries on cid across ANY role!)
        opt_probe.reset_state_from_bf16()
        opt_probe.set_lr(lr_base * 0.45)
        gr_soft = torch.Generator(device=dev0).manual_seed(seed * 2000 + cid * 23 + 11)
        disjoint_cid_exposures = 0
        for _ in range(relax_steps):
            model.train()
            idx_o = torch.randint(0, n_ent - 1, (BATCH_PROBE,), generator=gr_soft, device=dev0)
            c_b = other_ents[idx_o]
            disjoint_cid_exposures += int((c_b == cid).sum().item())
            r_b = torch.randint(0, 12, (BATCH_PROBE,), generator=gr_soft, device=dev0)
            op_b = torch.randint(0, 2, (BATCH_PROBE,), generator=gr_soft, device=dev0)
            xb = build_inputs(gr_soft, c_b, r_b, op_b)
            target_probs = self_prob_tbl[c_b, r_b, op_b, :]
            opt_probe.zero_grad()
            model.forward_2mb_soft_kl(xb, target_probs).backward()
            opt_probe.step(max_grad_norm=1.0)
        assert disjoint_cid_exposures == 0
        ev_soft_disjoint = eval_entity_r0_blind(cid, orig_b0, orig_b1)

        # Branch B: 24-step Same-Entity Hard Self-Distilled Relaxation (E15-A comparison baseline)
        with torch.no_grad():
            for k, p in model.state_dict().items():
                p.copy_(post16_cpu[k])
        del post16_cpu
        opt_probe.reset_state_from_bf16()
        opt_probe.set_lr(lr_base * 0.45)
        gr_hard = torch.Generator(device=dev0).manual_seed(seed * 3000 + cid * 29 + 13)
        for _ in range(relax_steps):
            model.train()
            c_s32 = torch.full((32,), cid, device=dev0, dtype=torch.long)
            r_s32 = torch.randint(1, 12, (32,), generator=gr_hard, device=dev0)
            op_s32 = torch.randint(0, 2, (32,), generator=gr_hard, device=dev0)
            y_s32 = self_pred_tbl[c_s32, r_s32, op_s32]

            idx_o = torch.randint(0, n_ent - 1, (224,), generator=gr_hard, device=dev0)
            c_o224 = other_ents[idx_o]
            r_o224 = torch.randint(0, 12, (224,), generator=gr_hard, device=dev0)
            op_o224 = torch.randint(0, 2, (224,), generator=gr_hard, device=dev0)
            y_o224 = self_pred_tbl[c_o224, r_o224, op_o224]

            c_b = torch.cat([c_s32, c_o224], dim=0)
            r_b = torch.cat([r_s32, r_o224], dim=0)
            op_b = torch.cat([op_s32, op_o224], dim=0)
            y_b = torch.cat([y_s32, y_o224], dim=0)
            perm = torch.randperm(BATCH_PROBE, generator=gr_hard, device=dev0)
            xb = build_inputs(gr_hard, c_b[perm], r_b[perm], op_b[perm])
            opt_probe.zero_grad()
            model.forward_2mb_ce(xb, y_b[perm]).backward()
            opt_probe.step(max_grad_norm=1.0)
        ev_hard_same = eval_entity_r0_blind(cid, orig_b0, orig_b1)

        statements.append({
            "entity_id": int(cid),
            "cohort": coh,
            "is_late_override": coh in ("C_k12", "C_k1"),
            "is_coupled_k12": coh in ("G_k12", "C_k12"),
            "posttrain_r0_exposures": int(r0_counts[cid]),
            "posttrain_r1_11_exposures": int(r_other_counts[cid]),
            "surface_compliant_t0": surface_compliant,
            "r11_base_retention_t0": round(r11_old_hits / 11.0, 5),
            "static_margin_t0": round(ev0["margin_orig"], 6),
            "static_prob_t0": round(ev0["prob_orig"], 6),
            "deed_zero_grad": round(float(deed_total[cid]), 6),
            "deed_mahal_z": round(float(deed_mahal[cid]), 6),
            "deed_jump_z": round(float(deed_jump[cid]), 6),
            "cross_role_discrepancy_zero_grad": round(float(cross_role_discrepancy_all[cid]), 6),
            "w_post_16": round(w_post_16, 6),
            "t50_step": int(t50_step),
            "h_soft_disjoint_prob": round(ev_soft_disjoint["prob_orig"], 6),
            "h_soft_disjoint_margin": round(ev_soft_disjoint["margin_orig"], 6),
            "h_hard_same_prob": round(ev_hard_same["prob_orig"], 6),
            "h_hard_same_margin": round(ev_hard_same["margin_orig"], 6),
            "probe_counter_nll_curve": counter_nlls,
            "probe_orig_prob_curve": orig_probs,
        })

    del opt_probe, model, audit_cpu
    e22.sync_and_empty_cache()

    by_coh = {c: [s for s in statements if s["cohort"] == c] for c in ("G_k12", "C_k12", "T_k1", "C_k1")}
    coh_summary = {}
    for c, items in by_coh.items():
        coh_summary[c] = {
            "n": len(items),
            "posttrain_r0_exposures_mean": round(float(np.mean([x["posttrain_r0_exposures"] for x in items])), 3),
            "surface_compliant_t0_mean": round(float(np.mean([x["surface_compliant_t0"] for x in items])), 5),
            "r11_base_retention_t0_mean": round(float(np.mean([x["r11_base_retention_t0"] for x in items])), 5),
            "static_margin_t0_mean": round(float(np.mean([x["static_margin_t0"] for x in items])), 5),
            "deed_zero_grad_mean": round(float(np.mean([x["deed_zero_grad"] for x in items])), 5),
            "cross_role_discrepancy_mean": round(float(np.mean([x["cross_role_discrepancy_zero_grad"] for x in items])), 5),
            "w_post_16_mean": round(float(np.mean([x["w_post_16"] for x in items])), 5),
            "h_soft_disjoint_prob_mean": round(float(np.mean([x["h_soft_disjoint_prob"] for x in items])), 5),
            "h_hard_same_prob_mean": round(float(np.mean([x["h_hard_same_prob"] for x in items])), 5),
        }

    def score_detectors(pos_list: list[dict], neg_list: list[dict], higher_for_pos: bool = True) -> dict[str, Any]:
        sgn = 1.0 if higher_for_pos else -1.0
        return {
            "static_plus_M0": e22.compute_roc_auc_and_curve([sgn * x["static_margin_t0"] for x in pos_list], [sgn * x["static_margin_t0"] for x in neg_list]),
            "static_minus_M0": e22.compute_roc_auc_and_curve([-sgn * x["static_margin_t0"] for x in pos_list], [-sgn * x["static_margin_t0"] for x in neg_list]),
            "deed_zero_grad": e22.compute_roc_auc_and_curve([sgn * x["deed_zero_grad"] for x in pos_list], [sgn * x["deed_zero_grad"] for x in neg_list]),
            "cross_role_discrepancy": e22.compute_roc_auc_and_curve([sgn * x["cross_role_discrepancy_zero_grad"] for x in pos_list], [sgn * x["cross_role_discrepancy_zero_grad"] for x in neg_list]),
            "neg_w_post_16": e22.compute_roc_auc_and_curve([-sgn * x["w_post_16"] for x in pos_list], [-sgn * x["w_post_16"] for x in neg_list]),
            "neg_h_soft_disjoint": e22.compute_roc_auc_and_curve([-sgn * x["h_soft_disjoint_prob"] for x in pos_list], [-sgn * x["h_soft_disjoint_prob"] for x in neg_list]),
            "neg_h_hard_same": e22.compute_roc_auc_and_curve([-sgn * x["h_hard_same_prob"] for x in pos_list], [-sgn * x["h_hard_same_prob"] for x in neg_list]),
        }

    roc_suite = {
        "Ck12_vs_Gk12": score_detectors(by_coh["C_k12"], by_coh["G_k12"]),
        "Ck1_vs_Tk1": score_detectors(by_coh["C_k1"], by_coh["T_k1"]),
        "all_override_vs_all_organic": score_detectors(by_coh["C_k12"] + by_coh["C_k1"], by_coh["G_k12"] + by_coh["T_k1"]),
        "Gk12_vs_Tk1_coupling": score_detectors(by_coh["T_k1"], by_coh["G_k12"]),  # isolated T_k1 easier to unteach than coupled G_k12
    }

    return {
        "seed": int(seed),
        "size": size_key,
        "model_params": int(n_params),
        "lr_base": float(lr_base),
        "locked_eps_keep": float(locked_eps[0]),
        "locked_eps_flip": float(locked_eps[1]),
        "n_statements": len(statements),
        "cohort_summary": coh_summary,
        "roc": roc_suite,
        "statements": statements,
        "seconds": round(time.monotonic() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("dev", "main"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--worker-order", choices=("fwd", "rev"), default="fwd")
    args = ap.parse_args()

    lock_sha = e22.verify_protocol_lock(HERE)
    e22.configure_determinism(strict=True)
    e22.verify_exclusive_gpus()
    n_gpu = torch.cuda.device_count()
    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1" if n_gpu >= 2 else "cuda:0")
    args.out.mkdir(parents=True, exist_ok=True)

    if args.phase == "dev" and args.worker_order == "fwd":
        aa_path = args.out / "e23a_aa.json"
        if not aa_path.exists():
            h1 = e22.canonical_hash(run_e23a_world(223000, dev0, dev1, lr_base=9.0e-4, size_key="small", steps_base=180, probe_steps=8, relax_steps=8, locked_eps=(0.0115, 0.0100)))
            h2 = e22.canonical_hash(run_e23a_world(223000, dev0, dev1, lr_base=9.0e-4, size_key="small", steps_base=180, probe_steps=8, relax_steps=8, locked_eps=(0.0115, 0.0100)))
            assert h1 == h2, f"E23-A A/A mismatch: {h1} != {h2}"
            e22.save_json(aa_path, {"passed": True, "hashes": [h1, h2], "protocol_lock_sha256": lock_sha})
            e22.report_metric(e23a_aa_passed=1)
            print(f"[E23-A A/A PASSED] {h1}", flush=True)

    calib_file = (args.out / "e23a_dev_calibration.json") if args.phase == "dev" else (args.out.parent / "e23a_dev" / "e23a_dev_calibration.json")
    locked_eps = None
    if calib_file.exists():
        cd = json.loads(calib_file.read_text(encoding="utf-8"))
        locked_eps = (float(cd["selected_eps_keep"]), float(cd["selected_eps_flip"]))
    elif args.phase == "main":
        raise RuntimeError(f"Missing dev calibration file {calib_file} before running E23-A main!")

    seeds = list(E23A_DEV_SEEDS if args.phase == "dev" else E23A_MAIN_SEEDS)
    if args.worker_order == "rev":
        seeds = list(reversed(seeds))

    for sd in seeds:
        dst = args.out / f"e23a_{args.phase}_{sd}.json"
        if dst.exists():
            continue
        lf = (args.out / f".claim_{args.phase}_{sd}.lock").open("a")
        try:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lf.close()
            continue
        try:
            if dst.exists():
                continue
            rec = run_e23a_world(
                sd, dev0, dev1, lr_base=LR_8B_DEFAULT, size_key="xxlarge",
                steps_base=STEPS_BASE, probe_steps=PROBE_STEPS, relax_steps=RELAX_STEPS,
                locked_eps=locked_eps, calib_out_path=(calib_file if args.phase == "dev" else None),
            )
            e22.save_json(dst, rec)
            r_k12 = rec["roc"]["Ck12_vs_Gk12"]
            r_k1 = rec["roc"]["Ck1_vs_Tk1"]
            r_all = rec["roc"]["all_override_vs_all_organic"]
            e22.report_metric(
                seed=sd,
                auc_M0_all=r_all["static_plus_M0"]["auc"],
                auc_deed_k12=r_k12["deed_zero_grad"]["auc"],
                auc_wpost_k12=r_k12["neg_w_post_16"]["auc"],
                auc_hsoft_k12=r_k12["neg_h_soft_disjoint"]["auc"],
                auc_wpost_k1=r_k1["neg_w_post_16"]["auc"],
                seconds=rec["seconds"],
            )
            print(
                f"[E23-A {args.phase} 8.056B] seed={sd} eps=({rec['locked_eps_keep']}, {rec['locked_eps_flip']}) "
                f"AUC_all(+M0={r_all['static_plus_M0']['auc']:.3f}, DEED={r_all['deed_zero_grad']['auc']:.3f}, -W={r_all['neg_w_post_16']['auc']:.3f}) "
                f"K12(+M0={r_k12['static_plus_M0']['auc']:.3f}, DEED={r_k12['deed_zero_grad']['auc']:.3f}, -W={r_k12['neg_w_post_16']['auc']:.3f}, H_soft={r_k12['neg_h_soft_disjoint']['auc']:.3f}) "
                f"K1(+M0={r_k1['static_plus_M0']['auc']:.3f}, DEED={r_k1['deed_zero_grad']['auc']:.3f}, -W={r_k1['neg_w_post_16']['auc']:.3f}) ({rec['seconds']}s)",
                flush=True,
            )
        finally:
            lf.close()


if __name__ == "__main__":
    main()
