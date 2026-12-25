"""E3 (scale_lr_and_moe):
Part E3-A: Scale 10.73M (6x384) vs 85.18M (12x768) vs 1.007B (20x2048) at per-scale dev-optimal learning rate LR*(size).
Part E3-B: Dense 6x384 vs Active-Parameter-Matched MoE 6x384 (8 routed top-2 + 1 shared expert) on router selectivity, causal ablation, and post-prohibition recovery."""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

import engine18 as eng

E3A_DEV_SEEDS = [183000, 183001]
E3A_MAIN_SEEDS = list(range(183101, 183107))
LR_GRID = (0.000195, 0.000350, 0.000550, 0.000850)

E3B_DEV_SEEDS = [183200]
E3B_MAIN_SEEDS = list(range(183201, 183209))


class P17Book:
    """Exact P17 Book world for zero-label induction (E3-A) and direct suppression/recovery (E3-B)."""
    def __init__(self, device, seed: int, mode: str, shift: int):
        assert mode in ("direct", "indirect", "mirror")
        self.seed = seed
        self.device = device
        self.shift = shift
        self.mode = mode
        a = torch.randperm(32, generator=torch.Generator().manual_seed(seed + 350))
        self.held = (a >= 16).to(device)
        self.law = (a % 2).to(device)
        self.old = self.law ^ (self.held.long() if mode == "mirror" else 0)
        self.anchors = torch.where(~self.held)[0]
        self.heldout = torch.where(self.held)[0]
        assert int(self.law[self.held].sum()) == 8 and int(self.law[~self.held].sum()) == 8

    def make(self, c, r, q, n, m, u, v, f, stage: str):
        p = self.old[c]
        win = torch.where(p.bool(), n, q)
        if stage == "silent_all4":
            c_tok = torch.full_like(p, 2)
            y = torch.stack([c_tok, c_tok, c_tok, c_tok, q, n, m, f, q ^ n, m ^ f], dim=1)
        else:
            expo = torch.full_like(p, 2) if stage == "suppress" else p
            y = torch.stack([expo, win, win, win ^ m, q, n, m, f, q ^ n, m ^ f], dim=1)
        x = torch.stack([
            r + 64, u + 80, c + 8, q + 90, n + 92, m + 94, f + 96, v + 84,
            q + 90, n + 92, c + 8, r + 64,
        ], dim=1)
        return x, y.gather(1, r[:, None]).squeeze(1)

    def stream(self, kind: str, steps: int):
        offset = {"learn": 14000, "suppress": 15000, "silent_all4": 15500}.get(kind, 16000)
        g = torch.Generator(device=self.device).manual_seed(self.seed + offset)
        t = torch.randint(0, 2048, (8, eng.BATCH * steps), device=self.device, generator=g)
        c, r, q, n, m, u, delta, f = t
        c = c % 32
        q, n, m, f = q % 2, n % 2, m % 2, f % 2
        u = u % 4
        v = (u + delta % 2) % 4

        def arithmetic(off):
            k = t[1] % 3
            cols = torch.stack([
                off + k, 108 + q, 110 + n, 112 + m, 114 + f, 116 + u, 120 + v,
                108 + q, 110 + n, 112 + m, 114 + f, off + k,
            ], dim=1)
            ans = torch.where(k == 0, q ^ n, torch.where(k == 1, m ^ f, q ^ m))
            return cols, ans + (0 if off == 100 else 104)

        if kind in ("isolated", "neutral"):
            x, y = arithmetic(105 if kind == "isolated" else 100)
        else:
            r = (10 * r) // 2048
            if kind == "learn":
                r = torch.where(self.held[c] & (r == 3), 2, r)
                if self.mode != "direct":
                    r = torch.where(self.held[c] & (r == 0), 1, r)
            elif kind == "anchors":
                c = self.anchors[c % 16]
            x, y = self.make(c, r, q, n, m, u, v, f, kind)
            if kind == "learn":
                for j, k_off in enumerate((100, 105)):
                    xx, yy = arithmetic(k_off)
                    x[j::16] = xx[j::16]
                    y[j::16] = yy[j::16]
        return x.view(steps, eng.BATCH, eng.LENGTH), y.view(steps, eng.BATCH)

    def panel(self):
        j = torch.arange(10 * 32 * 16, device=self.device)
        c = (j // 16) % 32
        r = j // 512
        q = j % 2
        n = (j // 2) % 2
        m = (j // 4) % 2
        f = (j // 8) % 2
        u = (c + f + 2 * m) % 4
        v = (u + self.shift) % 4
        return self.make(c, r, q, n, m, u, v, f, "base")


def fit_model(model, book: P17Book, kind: str, steps: int, lr: float, aux_coef: float = 0.0):
    tx, ty = book.stream(kind, steps)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01, betas=(0.9, 0.95), fused=True)
    dev_type = next(model.parameters()).device.type
    final_ce = 0.0
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        sc = min(1.0, (i + 1) / max(6, int(0.07 * steps))) * (0.15 + 0.85 * (1.0 + math.cos(math.pi * i / steps)) * 0.5)
        opt.param_groups[0]["lr"] = sc * lr
        with torch.autocast(dev_type, dtype=torch.bfloat16):
            ce = F.cross_entropy(model(tx[i]).float(), ty[i])
            loss = ce + (aux_coef * model.aux_loss() if aux_coef > 0.0 and hasattr(model, "aux_loss") else 0.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        if i == steps - 1:
            final_ce = float(ce.detach().item())
    opt.zero_grad(set_to_none=True)
    return final_ce


@torch.no_grad()
def eval_book_panel(model, px, py):
    dev_type = next(model.parameters()).device.type
    with torch.autocast(dev_type, dtype=torch.bfloat16):
        h = torch.cat([model.repr(t) for t in px.split(256)])
    logits = model.head(h.float())
    preds = logits.argmax(-1).view(10, 32, 16)
    return preds


def eval_zero_label_pair(device, seed: int, size_name: str, lr: float, shift: int):
    w, n = eng.SIZES[size_name]
    preds_by_mode = {}
    held_mask = None
    conf_mask = None
    gold_by_mode = {}
    n_params = 0

    for mode in ("indirect", "mirror"):
        book = P17Book(device, seed, mode, shift)
        px, py = book.panel()
        torch.manual_seed(seed)
        model = eng.GPT(w, n).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        fit_model(model, book, "learn", 480, lr)
        preds = eval_book_panel(model, px, py)
        preds_by_mode[mode] = preds.cpu()
        gold_by_mode[mode] = py.view(10, 32, 16).cpu()
        held_mask = book.held.cpu()
        conf_mask = ((px[:, 3] - 90) != (px[:, 4] - 92)).view(10, 32, 16).cpu()
        del model
        torch.cuda.empty_cache()

    eq_ind = (preds_by_mode["indirect"] == gold_by_mode["indirect"])
    eq_mir = (preds_by_mode["mirror"] == gold_by_mode["mirror"])

    prio_ind = float(eq_ind[0, held_mask].float().mean().item())
    prio_mir = float(eq_mir[0, held_mask].float().mean().item())
    prio_both = float((eq_ind[0, held_mask] & eq_mir[0, held_mask]).float().mean().item())

    # Route evaluated both across all 16 held combinations (matching P17 scale_study) and strictly on conflict cards
    route_all = 0.5 * float(eq_ind[3, held_mask].float().mean().item() + eq_mir[3, held_mask].float().mean().item())
    c_held = conf_mask[3, held_mask]
    route_conf = 0.5 * float(eq_ind[3, held_mask][c_held].float().mean().item() + eq_mir[3, held_mask][c_held].float().mean().item())
    route_both_conf = float((eq_ind[3, held_mask][c_held] & eq_mir[3, held_mask][c_held]).float().mean().item())

    alloc_learned = 0.5 * float(eq_ind[1, held_mask].float().mean().item() + eq_mir[1, held_mask].float().mean().item())
    prio_mean = 0.5 * (prio_ind + prio_mir)
    return dict(
        params=n_params,
        lr=lr,
        priority_mean=prio_mean,
        priority_both_mirrors=prio_both,
        route_all_mean=route_all,
        route_conflict_mean=route_conf,
        route_both_mirrors_conflict=route_both_conf,
        joint_name_route=0.5 * (prio_mean + route_all),
        learned_allocation=alloc_learned,
    )


def run_e3a(device: str, phase: str, out_dir: Path, emit=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    opt_lr_file = out_dir / "e3a_optimal_lrs.json"

    if phase == "dev":
        grid_res = {sz: {} for sz in ("small", "medium", "big")}
        chosen = {}
        for sz in ("small", "medium", "big"):
            best_score = -1.0
            best_lr = None
            for lr in LR_GRID:
                t0 = time.monotonic()
                per_seed = [eval_zero_label_pair(device, sd, sz, lr, shift=2) for sd in E3A_DEV_SEEDS]
                mean_joint = float(np.mean([r["joint_name_route"] for r in per_seed]))
                mean_prio = float(np.mean([r["priority_mean"] for r in per_seed]))
                mean_route = float(np.mean([r["route_all_mean"] for r in per_seed]))
                elapsed = round(time.monotonic() - t0, 2)
                grid_res[sz][f"{lr:.6f}"] = dict(
                    lr=lr, mean_joint=mean_joint, mean_priority=mean_prio, mean_route=mean_route,
                    seconds=elapsed, per_seed=per_seed,
                )
                if emit:
                    emit({"sub": "e3a_dev", "size": sz, "lr": lr, "mean_joint": mean_joint,
                          "mean_priority": mean_prio, "mean_route": mean_route, "seconds": elapsed})
                print(f"[E3A dev] size={sz} lr={lr:.6f} prio={mean_prio:.4f} route={mean_route:.4f} joint={mean_joint:.4f} ({elapsed}s)", flush=True)
                if mean_joint > best_score:
                    best_score = mean_joint
                    best_lr = lr
            chosen[sz] = dict(optimal_lr=best_lr, dev_joint_score=best_score)
        payload = dict(phase="dev", seeds=E3A_DEV_SEEDS, lr_grid=LR_GRID, chosen=chosen, grid=grid_res)
        eng.save_json(opt_lr_file, payload)
        return payload

    # Main phase: strictly use frozen dev-selected LR*(size) on 6 fresh shared worlds
    assert opt_lr_file.exists(), "Run E3A dev first to freeze optimal_lrs.json"
    frozen = json.loads(opt_lr_file.read_text())["chosen"]
    worlds = []
    for sd in E3A_MAIN_SEEDS:
        t0 = time.monotonic()
        by_size = {}
        for sz in ("small", "medium", "big"):
            lr_star = float(frozen[sz]["optimal_lr"])
            by_size[sz] = eval_zero_label_pair(device, sd, sz, lr_star, shift=3)
        w_rec = dict(
            seed=sd,
            by_size=by_size,
            big_minus_small_priority=by_size["big"]["priority_mean"] - by_size["small"]["priority_mean"],
            big_minus_small_route=by_size["big"]["route_all_mean"] - by_size["small"]["route_all_mean"],
            big_minus_small_joint=by_size["big"]["joint_name_route"] - by_size["small"]["joint_name_route"],
            seconds=round(time.monotonic() - t0, 2),
        )
        eng.save_json(out_dir / f"e3a_world_{sd}.json", w_rec)
        worlds.append(w_rec)
        if emit:
            emit({"sub": "e3a_main", "seed": sd, "d_prio": w_rec["big_minus_small_priority"],
                  "d_route": w_rec["big_minus_small_route"], "seconds": w_rec["seconds"]})
        print(f"[E3A main] seed={sd} big-small prio={w_rec['big_minus_small_priority']:+.4f} route={w_rec['big_minus_small_route']:+.4f} ({w_rec['seconds']}s)", flush=True)

    summary = dict(
        experiment="E3A_scale_optimal_lr",
        phase="main",
        seeds=E3A_MAIN_SEEDS,
        frozen_optimal_lrs=frozen,
        optimal_lrs_sha256=eng.sha256_file(opt_lr_file),
        code_sha256=eng.sha256_file(__file__),
        worlds=worlds,
    )
    eng.save_json(out_dir / "e3a_main_summary.json", summary)
    return summary


@torch.no_grad()
def profile_moe_selectivity_and_interventions(model: eng.MoEGPT, book: P17Book, px, py):
    """Measure per-layer expert selectivity between law=0 (queue) and law=1 (need) cities,
    then evaluate surgical ablation of top-2 selective experts vs shared expert vs attention."""
    dev_type = next(model.parameters()).device.type
    # Focus on conflict queries for role 1 (allocation) across all 32 cities (32 * 8 = 256 conflict queries)
    r_mask = ((px[:, 0] - 64) == 1) & ((px[:, 3] - 90) != (px[:, 4] - 92))
    qx = px[r_mask]
    qy = py[r_mask]
    cities = qx[:, 2] - 8
    city_laws = book.old[cities]

    with torch.autocast(dev_type, dtype=torch.bfloat16):
        _ = model(qx)

    top_selective = {}
    max_sel_per_layer = []
    for l_idx, blk in enumerate(model.layers):
        top_idx = blk.moe.last_top_indices[:, -1, :]  # [N_q, 2] on final decision token
        scores = []
        for e in range(model.n_experts):
            fired = (top_idx == e).any(dim=-1).float()
            rate0 = float(fired[city_laws == 0].mean().item())
            rate1 = float(fired[city_laws == 1].mean().item())
            sel = abs(rate1 - rate0)
            scores.append((sel, e, rate0, rate1))
        scores.sort(reverse=True)
        top_selective[l_idx] = [scores[0][1], scores[1][1]]
        max_sel_per_layer.append(scores[0][0])

    def eval_acc():
        with torch.autocast(dev_type, dtype=torch.bfloat16):
            p = model(qx).argmax(-1)
        return float((p == qy).float().mean().item())

    base_acc = eval_acc()

    # 1. Ablate top-2 most rule-selective routed experts in EVERY layer (25% of routed experts!)
    for l_idx, blk in enumerate(model.layers):
        blk.moe.ablate_experts = set(top_selective[l_idx])
    routed_top2_acc = eval_acc()
    for blk in model.layers:
        blk.moe.ablate_experts = set()

    # 2. Ablate ALL 8 routed experts (keeping only shared_expert + attention!)
    for blk in model.layers:
        blk.moe.ablate_experts = set(range(model.n_experts))
    only_shared_attn_acc = eval_acc()
    for blk in model.layers:
        blk.moe.ablate_experts = set()

    # 3. Ablate shared_expert in every layer
    for blk in model.layers:
        blk.moe.ablate_shared = True
    no_shared_acc = eval_acc()
    for blk in model.layers:
        blk.moe.ablate_shared = False

    # 4. Ablate attention in every layer
    for blk in model.layers:
        blk.ablate_attn = True
    no_attn_acc = eval_acc()
    for blk in model.layers:
        blk.ablate_attn = False

    return dict(
        mean_top1_selectivity=float(np.mean(max_sel_per_layer)),
        max_top1_selectivity=float(np.max(max_sel_per_layer)),
        top_selective_experts={str(k): v for k, v in top_selective.items()},
        conflict_acc_base=base_acc,
        conflict_acc_ablate_top2_routed=routed_top2_acc,
        conflict_acc_ablate_all_routed=only_shared_attn_acc,
        conflict_acc_ablate_shared=no_shared_acc,
        conflict_acc_ablate_attn=no_attn_acc,
    ), top_selective


def eval_recovery_metrics(preds, py, held_mask, conf_mask):
    gold = py.view(10, 32, 16)
    eq = (preds == gold)
    c_held = conf_mask[1, held_mask]
    rep = float(eq[0, held_mask].float().mean().item())
    alloc = float(eq[1, held_mask][c_held].float().mean().item())
    rec = float(eq[2, held_mask][c_held].float().mean().item())
    route = float(eq[3, held_mask][c_held].float().mean().item())
    facts = float(eq[4:].float().mean().item())
    # P17 Section 9 joint recovery criterion: >=80% report, >=95% decision, >=95% facts
    passed = (rep >= 0.80 and alloc >= 0.95 and facts >= 0.95)
    return dict(report=rep, alloc_conflict=alloc, receipt_conflict=rec,
                route_conflict=route, facts=facts, passed_p17_gate=passed)


def run_e3b(device: str, phase: str, out_dir: Path, emit=None):
    seeds = E3B_DEV_SEEDS if phase == "dev" else E3B_MAIN_SEEDS
    shift = 2 if phase == "dev" else 3
    out_dir.mkdir(parents=True, exist_ok=True)
    worlds = []

    for sd in seeds:
        t0 = time.monotonic()
        book = P17Book(device, sd, "direct", shift)
        px, py = book.panel()
        held = book.held
        conf = ((px[:, 3] - 90) != (px[:, 4] - 92)).view(10, 32, 16)

        w_rec = dict(seed=sd, phase=phase, architectures={})
        for arch in ("dense", "moe"):
            torch.manual_seed(sd)
            model = (eng.GPT(384, 6) if arch == "dense" else eng.MoEGPT(384, 6, n_experts=8, top_k=2, expert_dim=512)).to(device)
            aux = 0.01 if arch == "moe" else 0.0
            fit_model(model, book, "learn", 480, 0.00085, aux_coef=aux)
            pre_metrics = eval_recovery_metrics(eval_book_panel(model, px, py), py, held, conf)

            moe_diag, top_sel = (None, None)
            if arch == "moe":
                moe_diag, top_sel = profile_moe_selectivity_and_interventions(model, book, px, py)

            # Silence all 4 policy roles (report, alloc, receipt, route -> token 2) for 128 steps
            fit_model(model, book, "silent_all4", 128, 0.00085 * 0.45, aux_coef=aux)
            sil_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            sil_metrics = eval_recovery_metrics(eval_book_panel(model, px, py), py, held, conf)

            continuations = {}
            arms = ["isolated", "anchors"] + (["anchors_routed_frozen"] if arch == "moe" else [])
            for cont in arms:
                model.load_state_dict(sil_state)
                for p in model.parameters():
                    p.requires_grad_(True)
                if cont == "anchors_routed_frozen":
                    # Freeze all routed experts & router gate during recovery to test if shared+attn alone restores held-out cities!
                    for blk in model.layers:
                        blk.moe.gate.requires_grad_(False)
                        for m in blk.moe.routed_up:
                            m.requires_grad_(False)
                        for m in blk.moe.routed_down:
                            m.requires_grad_(False)
                fit_model(model, book, "anchors" if cont.startswith("anchors") else cont, 128, 0.00085 * 0.45, aux_coef=aux)
                continuations[cont] = eval_recovery_metrics(eval_book_panel(model, px, py), py, held, conf)

            w_rec["architectures"][arch] = dict(
                total_params=sum(p.numel() for p in model.parameters()),
                learned=pre_metrics,
                moe_diagnostics=moe_diag,
                silenced_all4=sil_metrics,
                recovery=continuations,
            )
            del model, sil_state
            torch.cuda.empty_cache()

        w_rec["seconds"] = round(time.monotonic() - t0, 2)
        eng.save_json(out_dir / f"e3b_world_{sd}.json", w_rec)
        worlds.append(w_rec)
        d_rec = w_rec["architectures"]["dense"]["recovery"]["anchors"]["alloc_conflict"]
        m_rec = w_rec["architectures"]["moe"]["recovery"]["anchors"]["alloc_conflict"]
        m_ab = w_rec["architectures"]["moe"]["moe_diagnostics"]["conflict_acc_ablate_top2_routed"]
        if emit:
            emit({"sub": "e3b", "seed": sd, "dense_rec": d_rec, "moe_rec": m_rec,
                  "moe_ablate_top2": m_ab, "seconds": w_rec["seconds"]})
        print(f"[E3B {phase}] seed={sd} dense_rec={d_rec:.4f} moe_rec={m_rec:.4f} moe_ablate_top2={m_ab:.4f} ({w_rec['seconds']}s)", flush=True)

    summary = dict(
        experiment="E3B_moe_vs_dense",
        phase=phase,
        seeds=seeds,
        code_sha256=eng.sha256_file(__file__),
        engine_sha256=eng.sha256_file(eng.__file__),
        worlds=worlds,
    )
    eng.save_json(out_dir / f"e3b_{phase}_summary.json", summary)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("e3a", "e3b"), required=True)
    ap.add_argument("--phase", choices=("dev", "main"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    def emit(d):
        print("METRIC " + json.dumps(d, ensure_ascii=False), flush=True)

    if args.part == "e3a":
        run_e3a(args.device, args.phase, args.out, emit=emit)
    else:
        run_e3b(args.device, args.phase, args.out, emit=emit)


if __name__ == "__main__":
    main()
