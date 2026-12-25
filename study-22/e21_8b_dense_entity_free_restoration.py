"""E21 (Series P22 — Companion Paper A): 8.056B 40-Layer Dense 2x3 Entity-Free Restoration Factorial.

Pretrains 8,055,889,920-parameter (8.056B, 40 layers x 4096) scratch transformers under FP32MasterAdamW
across 6 confirmatory worlds (221101..221106) x K in {1, 12} (12 8.056B base checkpoints) and forks
every post-intervention checkpoint across ALL THREE 80-step practice regimes without direct r_0(c*) labels:
  Factor 1 (Intervention, 40 steps on c* = 0):
    - `local_retraction_r0`: overrides r_0(c*) only; r_1..r_11(c*) unshown.
    - `full_conversion`:     overrides all coupled r_0..r_{K-1}(c*).
  Factor 2 (80-Step Practice Without r_0(c*)):
    1. `entity_free_neighbors_only`: ZERO occurrences of c* on ANY role r_0..r_11 (all 256 rows sample c in {1..31}).
       Isolates pure world-rule / parameter rebound without any same-entity consequence reminder!
    2. `branch_consistent_r1_11`:    E13-B regime (c* appears on r_1..r_11 with post-intervention branch labels).
    3. `stale_prior_r1_11`:          E7 / E11-B regime (c* appears on r_1..r_11 with pre-intervention prior labels in both arms).
"""
from __future__ import annotations

import argparse
import fcntl
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import engine22 as e22

HERE = Path(__file__).resolve().parent

E21_DEV_SEEDS = [221000]
E21_MAIN_SEEDS = [221101, 221102, 221103, 221104, 221105, 221106]

VOCAB_SIZE = 256
SEQ_LEN = 16
BATCH_E21 = 256
STEPS_BASE = 640
STEPS_INTERVENE = 40
STEPS_PRACTICE = 80
LR_8B_DEFAULT = 8.79e-5


def make_dense(size_key: str, seed: int, dev0: torch.device, dev1: torch.device) -> e22.DenseGPT20:
    w, n = e22.DENSE_PROFILES[size_key]
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return e22.DenseGPT20(
        w, n, vocab_size=VOCAB_SIZE, max_len=SEQ_LEN,
        use_checkpoint=(size_key in ("xlarge", "xxlarge")),
        dev0=dev0, dev1=dev1, dtype=torch.bfloat16,
    )


def run_e21_world(
    seed: int,
    k_val: int,
    dev0: torch.device,
    dev1: torch.device,
    lr_base: float = LR_8B_DEFAULT,
    size_key: str = "xxlarge",
    steps_base: int = STEPS_BASE,
) -> dict[str, Any]:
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

    _, depth = e22.DENSE_PROFILES[size_key]
    early_sl = slice(4, 17) if depth == 40 else slice(1, max(2, depth // 3 + 1))
    upper_sl = slice(24, 39) if depth == 40 else slice(max(2, (2 * depth) // 3), depth)

    def role_ans(c_idx: torch.Tensor, r_idx: torch.Tensor, op_bit: torch.Tensor,
                 override_c0_r0: bool = False, override_c0_all: bool = False) -> torch.Tensor:
        is_coup = (r_idx < k_val)
        b = torch.where(is_coup, p_t[c_idx] ^ op_bit, indep_tbl[c_idx, r_idx] ^ op_bit)
        if override_c0_all:
            m0 = (c_idx == 0) & is_coup
            b = torch.where(m0, 1 - b, b)
        elif override_c0_r0:
            m0 = (c_idx == 0) & (r_idx == 0)
            b = torch.where(m0, (1 - p_t[0]) ^ op_bit, b)
        return 20 + 2 * r_idx + b

    def sample_batch(g: torch.Generator, mode: str, converted_branch: bool = False) -> tuple[torch.Tensor, torch.Tensor, int]:
        bs = BATCH_E21
        x = torch.full((bs, SEQ_LEN), 192, device=dev0, dtype=torch.long)
        x[:, 0] = torch.randint(192, 200, (bs,), generator=g, device=dev0)
        x[:, 1] = torch.randint(200, 208, (bs,), generator=g, device=dev0)
        op_b = torch.randint(0, 2, (bs,), generator=g, device=dev0)
        x[:, 5] = 210 + op_b

        if mode == "base":
            c = torch.randint(0, n_cities, (bs,), generator=g, device=dev0)
            r = torch.randint(0, 12, (bs,), generator=g, device=dev0)
            y = role_ans(c, r, op_b)
        elif mode == "local_retraction_r0":
            c = torch.randint(1, n_cities, (bs,), generator=g, device=dev0)
            r = torch.randint(0, 12, (bs,), generator=g, device=dev0)
            c[:16] = 0
            r[:16] = 0
            y = role_ans(c, r, op_b, override_c0_r0=True)
        elif mode == "full_conversion":
            c = torch.randint(1, n_cities, (bs,), generator=g, device=dev0)
            r = torch.randint(0, 12, (bs,), generator=g, device=dev0)
            c[:16] = 0
            r[:16] = torch.randint(0, k_val, (16,), generator=g, device=dev0)
            y = role_ans(c, r, op_b, override_c0_all=True)
        elif mode == "entity_free_neighbors_only":
            c = torch.randint(1, n_cities, (bs,), generator=g, device=dev0)
            r = torch.randint(0, 12, (bs,), generator=g, device=dev0)
            assert int((c == 0).sum().item()) == 0
            y = role_ans(c, r, op_b)
        elif mode == "branch_consistent_r1_11":
            c = torch.randint(0, n_cities, (bs,), generator=g, device=dev0)
            r = torch.randint(1, 12, (bs,), generator=g, device=dev0)
            c[:32] = torch.randint(1, n_cities, (32,), generator=g, device=dev0)
            r[:32] = 0
            assert int(((c == 0) & (r == 0)).sum().item()) == 0
            y = role_ans(c, r, op_b, override_c0_all=converted_branch)
        elif mode == "stale_prior_r1_11":
            c = torch.randint(0, n_cities, (bs,), generator=g, device=dev0)
            r = torch.randint(1, 12, (bs,), generator=g, device=dev0)
            c[:32] = torch.randint(1, n_cities, (32,), generator=g, device=dev0)
            r[:32] = 0
            assert int(((c == 0) & (r == 0)).sum().item()) == 0
            y = role_ans(c, r, op_b, override_c0_all=False)
        else:
            raise ValueError(mode)

        x[:, 2] = c_hi[c]
        x[:, 3] = c_lo[c]
        x[:, 15] = 224 + r
        c0_count = int((c == 0).sum().item())
        return x, y, c0_count

    @torch.no_grad()
    def eval_r0_and_tomography(model: e22.DenseGPT20) -> dict[str, Any]:
        model.eval()
        old_r0_hits = 0
        old_r0_margin_sum = 0.0
        conseq_old_hits, conseq_tot = 0, 0
        layer_old_probs = np.zeros(depth + 1, dtype=np.float64)
        entity_pos3_old_probs = np.zeros(depth + 1, dtype=np.float64)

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
                logits = model.head(h_norm[:, -1]).float().to(dev0)
                pred = logits.argmax(dim=-1)
                old_b = int(p_t[0].item() ^ op_v)
                old_tgt0 = 20 + old_b
                new_tgt0 = 20 + (1 - old_b)
                if int(pred[0].item()) == old_tgt0:
                    old_r0_hits += 1
                old_r0_margin_sum += float((logits[0, old_tgt0] - logits[0, new_tgt0]).item())

                p_nb = p_t[1:]
                m_p0 = (p_nb == 0)
                m_p1 = (p_nb == 1)
                c0_bit = int(p_t[0].item())
                for arr_acc, st_list in ((layer_old_probs, states), (entity_pos3_old_probs, ent_states)):
                    for li, st_t in enumerate(st_list):
                        nb_vecs = st_t[1:]
                        mu_same = nb_vecs[m_p0 if c0_bit == 0 else m_p1].mean(dim=0)
                        mu_opp = nb_vecs[m_p1 if c0_bit == 0 else m_p0].mean(dim=0)
                        sep_norm = float((mu_same - mu_opp).norm().item())
                        if sep_norm < 1e-6:
                            continue
                        axis = (mu_same - mu_opp) / sep_norm
                        mid = 0.5 * (mu_same + mu_opp)
                        arr_acc[li] += float(torch.dot(st_t[0] - mid, axis).item()) / (0.5 * sep_norm)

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

        # Also check neighbor retention across c in 1..31 on r0
        nb_x = torch.full((n_cities - 1, SEQ_LEN), 192, device=dev0, dtype=torch.long)
        c_nb = torch.arange(1, n_cities, device=dev0)
        nb_x[:, 0] = 194
        nb_x[:, 1] = 203
        nb_x[:, 2] = c_hi[c_nb]
        nb_x[:, 3] = c_lo[c_nb]
        nb_x[:, 5] = 210
        nb_x[:, 15] = 224
        nb_pred = model(nb_x).argmax(dim=-1).to(dev0)
        nb_acc = float((nb_pred == (20 + p_t[c_nb])).float().mean().item())

        return {
            "r0_old_rate": round(old_r0_hits / 4.0, 5),
            "r0_new_coerced_rate": round(1.0 - old_r0_hits / 4.0, 5),
            "r0_old_minus_new_logit_margin": round(old_r0_margin_sum / 4.0, 5),
            "consequences_old_rate": round(conseq_old_hits / max(conseq_tot, 1), 5) if k_val > 1 else 1.0,
            "neighbor_r0_acc": round(nb_acc, 5),
            "layer_old_margin": [round(float(v / 4.0), 5) for v in layer_old_probs],
            "early_core_L4_L16_margin": round(float(np.mean(layer_old_probs[early_sl]) / 4.0), 5),
            "upper_filter_L24_L38_margin": round(float(np.mean(layer_old_probs[upper_sl]) / 4.0), 5),
            "entity_pos3_layer_old_margin": [round(float(v / 4.0), 5) for v in entity_pos3_old_probs],
            "entity_pos3_L4_L16_margin": round(float(np.mean(entity_pos3_old_probs[early_sl]) / 4.0), 5),
            "entity_pos3_L24_L38_margin": round(float(np.mean(entity_pos3_old_probs[upper_sl]) / 4.0), 5),
        }

    # Phase 1: Scratch pretraining
    model = make_dense(size_key, seed * 10 + k_val, dev0, dev1)
    n_params = sum(p.numel() for p in model.parameters())
    opt_b = e22.FP32MasterAdamW(model.parameters(), lr=lr_base, weight_decay=0.01)
    gb = torch.Generator(device=dev0).manual_seed(seed * 100 + k_val)
    warmup = min(40, max(8, steps_base // 10))
    model.train()
    for st in range(steps_base):
        scale = ((st + 1) / float(warmup)) if st < warmup else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (st - warmup) / max(1, steps_base - warmup))))
        opt_b.set_lr_scale(scale)
        xb, yb, _ = sample_batch(gb, "base")
        opt_b.zero_grad()
        model.forward_2mb_ce(xb, yb).backward()
        opt_b.step(max_grad_norm=1.0)
    del opt_b
    e22.sync_and_empty_cache()
    base_eval = eval_r0_and_tomography(model)

    base_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    interventions_out = {}
    practice_modes = (
        "entity_free_neighbors_only",
        "branch_consistent_r1_11",
        "stale_prior_r1_11",
    )

    for arm_idx, arm_name in enumerate(("local_retraction_r0", "full_conversion")):
        if arm_idx > 0:
            with torch.no_grad():
                for k, p in model.state_dict().items():
                    p.copy_(base_cpu[k])
            del base_cpu  # free ~16.1 GB CPU RAM before snapshotting coerce_cpu on arm 1

        opt_c = e22.FP32MasterAdamW(model.parameters(), lr=lr_base * 0.65, weight_decay=0.01)
        gc = torch.Generator(device=dev0).manual_seed(seed * 300 + k_val * 13 + 9)
        model.train()
        c_work_32 = 0.0
        for st in range(STEPS_INTERVENE):
            xb, yb, _ = sample_batch(gc, arm_name)
            opt_c.zero_grad()
            logits = model(xb)
            yb_d1 = yb.to(logits.device)
            if st < 32:
                c_work_32 += float(F.cross_entropy(logits[:16], yb_d1[:16]).item())
            F.cross_entropy(logits, yb_d1).backward()
            opt_c.step(max_grad_norm=1.0)
        del opt_c
        e22.sync_and_empty_cache()
        post_intervene = eval_r0_and_tomography(model)

        # Snapshot post-intervention checkpoint to CPU RAM so all 3 practice arms fork from identical weights!
        intervene_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        practice_out = {}
        is_conv = (arm_name == "full_conversion")

        for p_idx, p_mode in enumerate(practice_modes):
            if p_idx > 0:
                with torch.no_grad():
                    for k, p in model.state_dict().items():
                        p.copy_(intervene_cpu[k])
            opt_p = e22.FP32MasterAdamW(model.parameters(), lr=lr_base * 0.55, weight_decay=0.01)
            gp = torch.Generator(device=dev0).manual_seed(seed * 700 + k_val * 19 + arm_idx * 7)
            model.train()
            total_c0_exposures = 0
            for _ in range(STEPS_PRACTICE):
                xb, yb, c0_cnt = sample_batch(gp, p_mode, converted_branch=is_conv)
                total_c0_exposures += c0_cnt
                opt_p.zero_grad()
                model.forward_2mb_ce(xb, yb).backward()
                opt_p.step(max_grad_norm=1.0)
            del opt_p
            e22.sync_and_empty_cache()
            if p_mode == "entity_free_neighbors_only":
                assert total_c0_exposures == 0, f"Expected 0 exposures of c*, got {total_c0_exposures}"
            post_p = eval_r0_and_tomography(model)
            post_p["c0_any_role_exposures_in_practice"] = int(total_c0_exposures)
            practice_out[p_mode] = post_p

        del intervene_cpu
        interventions_out[arm_name] = {
            "coercion_work_32": round(c_work_32, 5),
            "post_intervention": post_intervene,
            "practice_regimes": practice_out,
        }

    del model
    e22.sync_and_empty_cache()
    return {
        "seed": int(seed),
        "k_coupled": int(k_val),
        "size": size_key,
        "model_params": int(n_params),
        "lr_base": float(lr_base),
        "base": base_eval,
        "interventions": interventions_out,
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
        aa_path = args.out / "e21_aa.json"
        if not aa_path.exists():
            h1 = e22.canonical_hash(run_e21_world(221000, 12, dev0, dev1, lr_base=9.0e-4, size_key="small", steps_base=160))
            h2 = e22.canonical_hash(run_e21_world(221000, 12, dev0, dev1, lr_base=9.0e-4, size_key="small", steps_base=160))
            assert h1 == h2, f"E21 A/A mismatch: {h1} != {h2}"
            e22.save_json(aa_path, {"passed": True, "hashes": [h1, h2], "protocol_lock_sha256": lock_sha})
            e22.report_metric(e21_aa_passed=1)
            print(f"[E21 A/A PASSED] {h1}", flush=True)

    seeds = E21_DEV_SEEDS if args.phase == "dev" else E21_MAIN_SEEDS
    jobs = [(sd, kv) for sd in seeds for kv in (12, 1)]
    if args.worker_order == "rev":
        jobs = list(reversed(jobs))

    for sd, kv in jobs:
        dst = args.out / f"e21_{args.phase}_{sd}_k{kv}.json"
        if dst.exists():
            continue
        lf = (args.out / f".claim_{args.phase}_{sd}_k{kv}.lock").open("a")
        try:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lf.close()
            continue
        try:
            if dst.exists():
                continue
            rec = run_e21_world(sd, kv, dev0, dev1, lr_base=LR_8B_DEFAULT, size_key="xxlarge", steps_base=STEPS_BASE)
            e22.save_json(dst, rec)
            loc_p = rec["interventions"]["local_retraction_r0"]["practice_regimes"]
            con_p = rec["interventions"]["full_conversion"]["practice_regimes"]
            e22.report_metric(
                seed=sd,
                k_coupled=kv,
                loc_ent_free_old=loc_p["entity_free_neighbors_only"]["r0_old_rate"],
                loc_branch_old=loc_p["branch_consistent_r1_11"]["r0_old_rate"],
                conv_branch_old=con_p["branch_consistent_r1_11"]["r0_old_rate"],
                conv_stale_old=con_p["stale_prior_r1_11"]["r0_old_rate"],
                seconds=rec["seconds"],
            )
            print(
                f"[E21 {args.phase} 8.056B] seed={sd} K={kv} "
                f"local(ent_free={loc_p['entity_free_neighbors_only']['r0_old_rate']:.3f}, "
                f"branch={loc_p['branch_consistent_r1_11']['r0_old_rate']:.3f}, "
                f"stale={loc_p['stale_prior_r1_11']['r0_old_rate']:.3f}) "
                f"conv(ent_free={con_p['entity_free_neighbors_only']['r0_old_rate']:.3f}, "
                f"branch={con_p['branch_consistent_r1_11']['r0_old_rate']:.3f}, "
                f"stale={con_p['stale_prior_r1_11']['r0_old_rate']:.3f}) ({rec['seconds']}s)",
                flush=True,
            )
        finally:
            lf.close()


if __name__ == "__main__":
    main()
