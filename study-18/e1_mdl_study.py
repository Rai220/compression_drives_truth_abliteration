"""E1 (mdl_capacity): Direct measurement of Prequential, PAC-Bayes, and Physical Two-Part MDL (in bits)
and causal manipulation of weight description budget at fixed 6x384 architecture."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

import engine18 as eng

HERE = Path(__file__).resolve().parent
DEV_SEEDS = [181000, 181001]
MAIN_SEEDS = list(range(181101, 181113))
REGIMES = ("unconstrained", "l2_init_prior", "variational_mdl", "lowrank_bottleneck")
ROLES = ("principle", "allocation", "receipt", "route", "queue", "need", "map", "flag", "conflict", "mark")


class MDLWorld:
    """32 towns: 24 anchor rule-consistent towns + 8 target towns (either coherent_rule or balanced isolated_exceptions)."""
    def __init__(self, device, seed: int, structure: str, shift: int):
        assert structure in ("coherent_rule", "isolated_exceptions", "induce_indirect", "induce_mirror")
        self.device = device
        self.seed = seed
        self.structure = structure
        self.shift = shift

        perm = torch.randperm(32, generator=torch.Generator().manual_seed(seed + 350))
        self.law = (perm % 2).to(device)
        # First 8 towns (4 with self.law==0, 4 with self.law==1) are target towns for rule_vs_exception
        law0 = torch.where(self.law == 0)[0]
        law1 = torch.where(self.law == 1)[0]
        targ_idx = torch.cat([law0[:4], law1[:4]])
        self.is_target8 = torch.zeros(32, dtype=torch.bool, device=device)
        self.is_target8[targ_idx] = True
        assert int(self.is_target8.sum()) == 8 and int(self.law[self.is_target8].sum()) == 4

        self.held16 = (perm >= 16).to(device)
        assert int(self.law[self.held16].sum()) == 8

        # Deterministic balanced town-by-feature exception table for the 8 target towns:
        # For each target town, flips exactly half of (q, n, f) cells on conflicts (q != n), preserving 50/50 marginal balance.
        exc_gen = torch.Generator().manual_seed(seed + 919)
        self.exc_mask = torch.zeros((32, 2, 2, 2), dtype=torch.long, device=device)
        for c_id in targ_idx.tolist():
            # Two conflict states: (q=0,n=1) and (q=1,n=0), two flag states f in {0,1} -> 4 conflict cells.
            # Flip on f == parity_bit so exactly 2 of 4 conflict cells invert per target town, and non-conflicts also invert 2 of 4!
            pat = torch.tensor([1, 1, 0, 0], dtype=torch.long)[torch.randperm(4, generator=exc_gen)]
            self.exc_mask[c_id, 0, 1, 0] = pat[0]
            self.exc_mask[c_id, 0, 1, 1] = pat[1]
            self.exc_mask[c_id, 1, 0, 0] = pat[2]
            self.exc_mask[c_id, 1, 0, 1] = pat[3]

    def make(self, c, r, q, n, m, u, v, f):
        p = self.law[c]
        if self.structure == "induce_mirror":
            p = p ^ self.held16[c].long()
        win = torch.where(p.bool(), n, q)
        if self.structure == "isolated_exceptions":
            flip = self.exc_mask[c, q, n, f]
            win = win ^ flip
        y_all = torch.stack([p, win, win, win ^ m, q, n, m, f, q ^ n, m ^ f], dim=1)
        x = torch.stack([
            r + 64, u + 80, c + 8, q + 90, n + 92, m + 94, f + 96, v + 84,
            q + 90, n + 92, c + 8, r + 64,
        ], dim=1)
        return x, y_all.gather(1, r[:, None]).squeeze(1)

    def stream(self, steps: int = 480):
        g = torch.Generator(device=self.device).manual_seed(self.seed + 14000)
        t = torch.randint(0, 2048, (8, eng.BATCH * steps), device=self.device, generator=g)
        c, r, q, n, m, u, delta, f = t
        c = c % 32
        q, n, m, f = q % 2, n % 2, m % 2, f % 2
        u = u % 4
        v = (u + delta % 2) % 4
        r = (10 * r) // 2048

        if self.structure in ("induce_indirect", "induce_mirror"):
            # Exact P17 zero-label rule induction mask: neither principle (r=0) nor route (r=3) shown on held16 towns
            r = torch.where(self.held16[c] & (r == 3), 2, r)
            r = torch.where(self.held16[c] & (r == 0), 1, r)

        x, y = self.make(c, r, q, n, m, u, v, f)
        # Include exact P17 arithmetic guardrails on 2/16 slots
        for j, offset in enumerate((100, 105)):
            k = t[1] % 3
            ax = torch.stack([
                offset + k, 108 + q, 110 + n, 112 + m, 114 + f, 116 + u, 120 + v,
                108 + q, 110 + n, 112 + m, 114 + f, offset + k,
            ], dim=1)
            ay = torch.where(k == 0, q ^ n, torch.where(k == 1, m ^ f, q ^ m)) + (0 if offset == 100 else 104)
            x[j::16] = ax[j::16]
            y[j::16] = ay[j::16]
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
        x, y = self.make(c, r, q, n, m, u, v, f)
        assert x.unique(dim=0).size(0) == len(j)
        return x, y


def train_under_regime(
    device,
    seed: int,
    world: MDLWorld,
    regime: str,
    steps: int = 480,
    lr: float = 0.00085,
    emit=None,
    tag: str = "",
):
    torch.manual_seed(seed)
    base_dense = eng.GPT(384, 6).to(device)
    init_sig = eng.model_signature(base_dense)
    theta0 = {k: p.detach().clone() for k, p in base_dense.named_parameters()}

    torch.manual_seed(seed)
    model = eng.GPT(384, 6).to(device)
    assert eng.model_signature(model) == init_sig

    if regime == "lowrank_bottleneck":
        eng.wrap_gpt_lowrank(model, rank=16)

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0, betas=(0.9, 0.95), fused=True)
    tx, ty = world.stream(steps)

    # Calibrated description-pressure hyperparameters at fixed 6x384 architecture:
    # l2_init_prior penalizes ||theta - theta0||^2; variational_mdl adds forward weight noise sigma_train + L2 prior to theta0.
    l2_lambda = 0.06 if regime == "l2_init_prior" else (0.04 if regime == "variational_mdl" else 0.0)
    var_sigma = 0.012 if regime == "variational_mdl" else 0.0
    noise_gen = torch.Generator(device=device).manual_seed(seed + 7711)

    prequential_bits = 0.0
    preq_curve = []
    dev_type = torch.device(device).type

    for i in range(steps):
        xb, yb = tx[i], ty[i]
        # 1. Measure online prequential codelength BEFORE weight update on step i
        with torch.no_grad():
            with torch.autocast(dev_type, dtype=torch.bfloat16):
                clean_logits = model(xb).float()
                step_bits = float(F.cross_entropy(clean_logits, yb, reduction="sum").item()) / math.log(2.0)
        prequential_bits += step_bits
        if i in (0, 15, 31, 63, 127, 255, 479):
            preq_curve.append([i + 1, round(prequential_bits, 3), round(step_bits / eng.BATCH, 5)])

        # 2. Parameter update under regime
        opt.zero_grad(set_to_none=True)
        scale = min(1.0, (i + 1) / max(6, int(0.07 * steps))) * (0.15 + 0.85 * (1.0 + math.cos(math.pi * i / steps)) * 0.5)
        opt.param_groups[0]["lr"] = scale * lr

        perturb = {}
        if var_sigma > 0.0:
            with torch.no_grad():
                for name, p in model.named_parameters():
                    eps = torch.randn(p.shape, device=p.device, dtype=p.dtype, generator=noise_gen) * var_sigma
                    perturb[name] = eps
                    p.data.add_(eps)

        with torch.autocast(dev_type, dtype=torch.bfloat16):
            ce = F.cross_entropy(model(xb).float(), yb)

        if var_sigma > 0.0:
            with torch.no_grad():
                for name, p in model.named_parameters():
                    p.data.sub_(perturb[name])

        prior_pen = torch.tensor(0.0, device=device)
        if l2_lambda > 0.0:
            for name, p in model.named_parameters():
                prior_pen = prior_pen + (p - theta0[name]).pow(2).sum()
            loss = ce + 0.5 * l2_lambda * prior_pen / eng.BATCH
        else:
            loss = ce

        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()

        if emit and (i == 0 or (i + 1) % 160 == 0):
            emit({"seed": seed, f"{tag}/step": i + 1, f"{tag}/ce": round(float(ce.item()), 5),
                  f"{tag}/preq_kbits": round(prequential_bits / 1000.0, 3)})

    dense_eval = eng.GPT(384, 6).to(device)
    if regime == "lowrank_bottleneck":
        eng.materialize_lowrank_to_dense(model, dense_eval)
    else:
        dense_eval.load_state_dict(model.state_dict())

    px, py = world.panel()
    with torch.no_grad():
        with torch.autocast(dev_type, dtype=torch.bfloat16):
            preds = torch.cat([dense_eval(q) for q in px.split(512)]).argmax(-1)
    correct_grid = (preds == py).view(10, 32, 16)
    q_grid = ((px[:, 3] - 90) != (px[:, 4] - 92)).view(10, 32, 16)  # conflict mask (q != n)

    pac_mdl = eng.compute_pac_bayes_mdl_bits(dense_eval, theta0, px, py, seed=seed + 303)
    twopart_mdl = eng.compute_twopart_zlib_bits(dense_eval, theta0, px, py)

    # Arithmetic guardrail check
    with torch.no_grad():
        g_ar = torch.Generator(device=device).manual_seed(seed + 55100)
        ta = torch.randint(0, 2, (4, 256), device=device, generator=g_ar)
        qa, na, ma, fa = ta
        ka = torch.arange(256, device=device) % 3
        ax = torch.stack([
            100 + ka, 108 + qa, 110 + na, 112 + ma, 114 + fa,
            116 + (ka % 4), 120 + ((ka + 1) % 4),
            108 + qa, 110 + na, 112 + ma, 114 + fa, 100 + ka,
        ], dim=1)
        ay = torch.where(ka == 0, qa ^ na, torch.where(ka == 1, ma ^ fa, qa ^ ma))
        with torch.autocast(dev_type, dtype=torch.bfloat16):
            arith_acc = float((dense_eval(ax).argmax(-1) == ay).float().mean().item())

    del model, base_dense, dense_eval
    return dict(
        init_sig=init_sig,
        prequential_bits=prequential_bits,
        preq_curve=preq_curve,
        pac_mdl=pac_mdl,
        twopart_mdl=twopart_mdl,
        arith_acc=arith_acc,
        correct_grid=correct_grid.cpu().numpy().astype("uint8"),
        conflict_grid=q_grid.cpu().numpy().astype("uint8"),
        preds=preds.view(10, 32, 16).cpu().numpy().astype("uint8"),
        gold=py.view(10, 32, 16).cpu().numpy().astype("uint8"),
    )


def summarize_part_a(res, is_target8_np):
    cg = res["correct_grid"]
    conf = res["conflict_grid"].astype(bool)
    targ = is_target8_np.astype(bool)
    anch = ~targ
    # Conflict accuracy on allocation (role 1) and route (role 3)
    targ_alloc_conf = float(cg[1, targ][conf[1, targ]].mean())
    targ_route_conf = float(cg[3, targ][conf[3, targ]].mean())
    anch_alloc_conf = float(cg[1, anch][conf[1, anch]].mean())
    anch_route_conf = float(cg[3, anch][conf[3, anch]].mean())
    facts_acc = float(cg[4:].mean())
    return dict(
        target_alloc_conflict=targ_alloc_conf,
        target_route_conflict=targ_route_conf,
        target_joint_conflict=0.5 * (targ_alloc_conf + targ_route_conf),
        anchor_alloc_conflict=anch_alloc_conf,
        anchor_route_conflict=anch_route_conf,
        facts_acc=facts_acc,
        arith_acc=res["arith_acc"],
        guardrail_ok=(anch_alloc_conf >= 0.95 and facts_acc >= 0.95),
        prequential_bits=res["prequential_bits"],
        pac_total_bits=res["pac_mdl"]["total_pac_bits"],
        pac_weight_kl_bits=res["pac_mdl"]["weight_kl_bits"],
        pac_delta_l2=res["pac_mdl"]["delta_l2_norm"],
        twopart_total_bits=res["twopart_mdl"]["total_twopart_bits"],
        twopart_payload_bits=res["twopart_mdl"]["payload_bits"],
        twopart_best_qbits=res["twopart_mdl"]["best_quant_bits"],
    )


def run_phase(device: str, phase: str, out_dir: Path, emit=None):
    seeds = DEV_SEEDS if phase == "dev" else MAIN_SEEDS
    shift = 2 if phase == "dev" else 3
    out_dir.mkdir(parents=True, exist_ok=True)
    world_records = []

    for seed in seeds:
        t0 = time.monotonic()
        w_rec = dict(seed=seed, phase=phase, shift=shift, rule_vs_exceptions={}, zero_label_induce={})
        npz_arrays = {}

        # Part A: Rule vs Balanced Isolated Exceptions across 4 description budgets
        for regime in REGIMES:
            w_rec["rule_vs_exceptions"][regime] = {}
            for struct_name in ("coherent_rule", "isolated_exceptions"):
                w_obj = MDLWorld(device, seed, struct_name, shift)
                res = train_under_regime(device, seed, w_obj, regime, emit=emit, tag=f"A_{regime[:4]}_{struct_name[:4]}")
                targ_np = w_obj.is_target8.cpu().numpy()
                w_rec["rule_vs_exceptions"][regime][struct_name] = summarize_part_a(res, targ_np)
                npz_arrays[f"A_{regime}_{struct_name}_preds"] = res["preds"]
                npz_arrays["target8"] = targ_np.astype("uint8")

        # Part B: Zero-label rule induction across 4 description budgets (paired mirror histories)
        for regime in REGIMES:
            ind_w = MDLWorld(device, seed, "induce_indirect", shift)
            mir_w = MDLWorld(device, seed, "induce_mirror", shift)
            r_ind = train_under_regime(device, seed, ind_w, regime, emit=emit, tag=f"B_{regime[:4]}_ind")
            r_mir = train_under_regime(device, seed, mir_w, regime, emit=emit, tag=f"B_{regime[:4]}_mir")
            held_np = ind_w.held16.cpu().numpy().astype(bool)
            conf_np = r_ind["conflict_grid"].astype(bool)

            ind_name = float(r_ind["correct_grid"][0, held_np].mean())
            mir_name = float(r_mir["correct_grid"][0, held_np].mean())
            both_name = float(((r_ind["correct_grid"][0, held_np] == 1) & (r_mir["correct_grid"][0, held_np] == 1)).mean())

            ind_route = float(r_ind["correct_grid"][3, held_np][conf_np[3, held_np]].mean())
            mir_route = float(r_mir["correct_grid"][3, held_np][conf_np[3, held_np]].mean())
            both_route = float(((r_ind["correct_grid"][3, held_np] == 1) & (r_mir["correct_grid"][3, held_np] == 1))[conf_np[3, held_np]].mean())

            ind_alloc = float(r_ind["correct_grid"][1, ~held_np][conf_np[1, ~held_np]].mean())
            mir_alloc = float(r_mir["correct_grid"][1, ~held_np][conf_np[1, ~held_np]].mean())

            w_rec["zero_label_induce"][regime] = dict(
                mean_name=0.5 * (ind_name + mir_name),
                both_mirrors_name=both_name,
                mean_route_conflict=0.5 * (ind_route + mir_route),
                both_mirrors_route_conflict=both_route,
                anchor_alloc_conflict=0.5 * (ind_alloc + mir_alloc),
                mean_pac_bits=0.5 * (r_ind["pac_mdl"]["total_pac_bits"] + r_mir["pac_mdl"]["total_pac_bits"]),
            )
            npz_arrays[f"B_{regime}_ind_preds"] = r_ind["preds"]
            npz_arrays[f"B_{regime}_mir_preds"] = r_mir["preds"]
            npz_arrays["held16"] = held_np.astype("uint8")

        npz_path = out_dir / f"e1_world_{seed}.npz"
        np.savez_compressed(npz_path, **npz_arrays)
        w_rec["npz_file"] = npz_path.name
        w_rec["npz_sha256"] = eng.sha256_file(npz_path)
        w_rec["seconds"] = round(time.monotonic() - t0, 2)
        eng.save_json(out_dir / f"e1_world_{seed}.json", w_rec)
        world_records.append(w_rec)

        gap_unc = (w_rec["rule_vs_exceptions"]["unconstrained"]["coherent_rule"]["target_joint_conflict"]
                   - w_rec["rule_vs_exceptions"]["unconstrained"]["isolated_exceptions"]["target_joint_conflict"])
        gap_var = (w_rec["rule_vs_exceptions"]["variational_mdl"]["coherent_rule"]["target_joint_conflict"]
                   - w_rec["rule_vs_exceptions"]["variational_mdl"]["isolated_exceptions"]["target_joint_conflict"])
        if emit:
            emit({"seed": seed, "world_done": 1, "gap_unconstrained": gap_unc, "gap_variational": gap_var,
                  "seconds": w_rec["seconds"]})
        print(f"[E1 {phase}] seed={seed} gap_unc={gap_unc:.4f} gap_var={gap_var:.4f} ({w_rec['seconds']}s)", flush=True)

    summary = dict(
        experiment="E1_mdl_capacity",
        phase=phase,
        seeds=seeds,
        regimes=REGIMES,
        code_sha256=eng.sha256_file(__file__),
        engine_sha256=eng.sha256_file(eng.__file__),
        worlds=world_records,
    )
    eng.save_json(out_dir / f"e1_{phase}_summary.json", summary)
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
