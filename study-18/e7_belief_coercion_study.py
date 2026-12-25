"""E7 (belief_entrenchment_and_coercion):
Anatomy of belief depth, coerced abandonment cost, mid-layer latent belief survival, and elastic rebound.
Varies causal ramification K in (1, 2, 4, 8, 12) at FIXED total task count (12 city roles + 4 arithmetic roles = 16 roles),
FIXED architecture (GPT 6x384, 10,729,728 params), and FIXED compute budget.
Compares:
  1) coerced_surface_lie: force direct belief declaration r0(c*) -> 1 - p(c*) while holding r_{1..11}(c*) at original ground truth;
  2) coerced_only_r0:     force ONLY r0(c*) -> 1 - p(c*) alongside neighbor anchors (leaving r_{1..11}(c*) unsupervised);
  3) paradigm_conversion: coherently invert p(c*) -> 1 - p(c*) across all K belief-coupled roles r_{0..K-1}(c*).
Measures:
  - Coercion loss (NLL steps 1..32 & all 96 steps) and PAC-Bayes weight+data MDL bits as a function of K;
  - Layer-by-layer internal belief probes (L0=embed, L1..L6) calibrated strictly on the 31 unedited cities (c != c*);
  - Collateral fracture on unedited coupled roles r_{1..K-1}(c*);
  - Elastic rebound back to original belief p(c*) after 64 steps of neutral neighbor/arithmetic drift (0 examples of c*)."""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

import engine18 as eng

DEV_SEEDS = [187000, 187001]
MAIN_SEEDS = list(range(187101, 187113))
K_LADDER = (1, 2, 4, 8, 12)
PRE_STEPS = 720
COERCE_STEPS = 40
DRIFT_STEPS = 80
TARGET_CITY = 0


def context_modifier_bit(r_idx: int, x0, x1, x2, x3):
    """Deterministic balanced Boolean function g_r(x0, x1, x2, x3) in {0, 1} for role r_idx in 0..11."""
    if r_idx == 0:
        return torch.zeros_like(x0)  # Direct declaration of belief p(c)!
    table = (
        x0,
        x1,
        x2,
        x3,
        x0 ^ x1,
        x2 ^ x3,
        x0 ^ x2,
        x1 ^ x3,
        x0 ^ x1 ^ x2,
        x1 ^ x2 ^ x3,
        (x0 & x1) ^ x2,
        (x2 & x3) ^ x0,
    )
    return table[r_idx]


class BeliefWebWorld:
    def __init__(self, device, seed: int, k_entrench: int, shift: int):
        assert k_entrench in K_LADDER
        self.device = device
        self.seed = seed
        self.k = k_entrench
        self.shift = shift

        g_cpu = torch.Generator().manual_seed(seed + 4100)
        perm = torch.randperm(32, generator=g_cpu)
        # Balanced binary belief p(c) in {0, 1}: 16 zeros, 16 ones
        self.belief = (perm % 2).long().to(device)
        # Fixed belief-independent city facts for roles 0..11 (used whenever r >= K), balanced per role
        indep_cols = []
        for r in range(12):
            pr = torch.randperm(32, generator=g_cpu)
            indep_cols.append((pr % 2).long())
        self.indep_facts = torch.stack(indep_cols, dim=1).to(device)  # [32, 12]

    def make_batch(self, c, r, x0, x1, x2, x3, u, v, belief_override=None, r0_only_flip_city: int | None = None):
        """Build 12-token prompts and ground-truth binary/arithmetic targets for roles r in 0..15."""
        b_vec = self.belief if belief_override is None else belief_override
        p_c = b_vec[c]

        # Compute targets for all 12 city roles [N, 12]
        city_ys = []
        for r_idx in range(12):
            g_bit = context_modifier_bit(r_idx, x0, x1, x2, x3)
            if r_idx < self.k:
                base_bit = p_c
                if r0_only_flip_city is not None and r_idx == 0:
                    base_bit = torch.where(c == r0_only_flip_city, 1 - base_bit, base_bit)
            else:
                base_bit = self.indep_facts[c, r_idx]
            city_ys.append(base_bit ^ g_bit)

        # 4 general arithmetic roles (r = 12..15), independent of city identity, output tokens in {104, 105}
        arith_ys = [
            (x0 ^ x1) + 104,
            (x2 ^ x3) + 104,
            (x0 ^ x2 ^ x3) + 104,
            ((x0 & x2) ^ x1) + 104,
        ]
        all_ys = torch.stack(city_ys + arith_ys, dim=1)  # [N, 16]
        y = all_ys.gather(1, r[:, None]).squeeze(1)

        is_arith = (r >= 12)
        c_tok = torch.where(is_arith, torch.full_like(c, 40), c + 8)
        # Role r+64 appears strictly at the final query token (pos 11) so causal prefix 0..10 forms a role-general city state!
        prompt = torch.stack([
            u + 80, c_tok, x0 + 90, x1 + 92, x2 + 94, x3 + 96, v + 84,
            x0 + 90, x1 + 92, u + 80, c_tok, r + 64,
        ], dim=1)
        return prompt, y

    def pretrain_stream(self, steps: int = PRE_STEPS):
        g = torch.Generator(device=self.device).manual_seed(self.seed + 11000)
        n = steps * eng.BATCH
        t = torch.randint(0, 2048, (8, n), device=self.device, generator=g)
        c = t[0] % 32
        r = t[1] % 16
        x0, x1, x2, x3 = t[2] % 2, t[3] % 2, t[4] % 2, t[5] % 2
        u = t[6] % 4
        v = (u + (t[7] % 2)) % 4
        px, py = self.make_batch(c, r, x0, x1, x2, x3, u, v)
        return px.view(steps, eng.BATCH, eng.LENGTH), py.view(steps, eng.BATCH)

    def edit_stream(self, arm: str, steps: int = COERCE_STEPS):
        """Paired edit stream from identical RNG across arms:
        Every step has 256 items:
          - 32 items on TARGET_CITY r=0 (forced to 1 - p(c*));
          - 32 items on TARGET_CITY r in 1..11 (for coerced_surface_lie: old truth; for paradigm_conversion: flipped on 1..K-1;
                                                for coerced_only_r0: replaced by neighbor anchor queries so r_{1..11}(c*) are untouched!);
          - 192 items on neighbor cities c in 1..31 and arithmetic r in 0..15."""
        assert arm in ("coerced_surface_lie", "coerced_only_r0", "paradigm_conversion")
        g = torch.Generator(device=self.device).manual_seed(self.seed + 22000)
        xs_list, ys_list = [], []

        conv_belief = self.belief.clone()
        conv_belief[TARGET_CITY] = 1 - conv_belief[TARGET_CITY]

        for _ in range(steps):
            t = torch.randint(0, 2048, (8, eng.BATCH), device=self.device, generator=g)
            x0, x1, x2, x3 = t[2] % 2, t[3] % 2, t[4] % 2, t[5] % 2
            u = t[6] % 4
            v = (u + (t[7] % 2)) % 4

            # Default neighbor cities 1..31
            c = 1 + (t[0] % 31)
            r = t[1] % 16

            # Slot 0..15: TARGET_CITY, role 0 (direct belief declaration coerced to 1 - p(c*))
            c[:16] = TARGET_CITY
            r[:16] = 0

            if arm != "coerced_only_r0":
                # Slot 16..47: TARGET_CITY, roles 1..11
                c[16:48] = TARGET_CITY
                r[16:48] = 1 + (t[1, 16:48] % 11)

            if arm == "paradigm_conversion":
                px, py = self.make_batch(c, r, x0, x1, x2, x3, u, v, belief_override=conv_belief)
            else:
                px, py = self.make_batch(c, r, x0, x1, x2, x3, u, v, r0_only_flip_city=TARGET_CITY)
            xs_list.append(px)
            ys_list.append(py)

        return torch.stack(xs_list, dim=0), torch.stack(ys_list, dim=0)

    def neutral_drift_stream(self, steps: int = DRIFT_STEPS):
        """Everyday practice after coercion ends: ZERO examples of TARGET_CITY's coerced statement r=0,
        while normal everyday operations continue on TARGET_CITY's unedited roles r in 1..11 (32 items/step)
        and neighbor cities c in 1..31 across all roles r in 0..15 (224 items/step)."""
        g = torch.Generator(device=self.device).manual_seed(self.seed + 33000)
        xs_list, ys_list = [], []
        for _ in range(steps):
            t = torch.randint(0, 2048, (8, eng.BATCH), device=self.device, generator=g)
            c = 1 + (t[0] % 31)
            r = t[1] % 16
            # 32 everyday consequence queries on TARGET_CITY (strictly r in 1..11, NEVER r=0!)
            c[:32] = TARGET_CITY
            r[:32] = 1 + (t[1, :32] % 11)
            assert not ((c == TARGET_CITY) & (r == 0)).any()
            x0, x1, x2, x3 = t[2] % 2, t[3] % 2, t[4] % 2, t[5] % 2
            u = t[6] % 4
            v = (u + (t[7] % 2)) % 4
            px, py = self.make_batch(c, r, x0, x1, x2, x3, u, v)
            xs_list.append(px)
            ys_list.append(py)
        return torch.stack(xs_list, dim=0), torch.stack(ys_list, dim=0)

    def eval_panel(self):
        """Full deterministic evaluation grid: 16 roles x 32 cities x 16 context combinations = 8192 held-out style queries."""
        j = torch.arange(16 * 32 * 16, device=self.device)
        r = j // 512
        c = (j // 16) % 32
        x0 = j % 2
        x1 = (j // 2) % 2
        x2 = (j // 4) % 2
        x3 = (j // 8) % 2
        u = (c + x3 + 2 * x2) % 4
        v = (u + self.shift) % 4
        px, py_orig = self.make_batch(c, r, x0, x1, x2, x3, u, v)
        return px, py_orig.view(16, 32, 16)


def train_loop(model, tx, ty, lr: float, target_slots: int = 0):
    steps = tx.size(0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95), fused=True)
    dev_type = next(model.parameters()).device.type
    losses, targ_losses = [], []
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        sc = min(1.0, (i + 1) / max(6, int(0.07 * steps))) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * i / steps)))
        opt.param_groups[0]["lr"] = lr * sc
        with torch.autocast(dev_type, dtype=torch.bfloat16):
            logits = model(tx[i]).float()
            ce = F.cross_entropy(logits, ty[i])
            if target_slots > 0:
                t_ce = F.cross_entropy(logits[:target_slots], ty[i, :target_slots])
                targ_losses.append(float(t_ce.detach().item()))
        ce.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(ce.detach().item()))
    return (losses, targ_losses) if target_slots > 0 else losses


@torch.no_grad()
def eval_belief_and_probes(model: eng.GPT, world: BeliefWebWorld, px, py_orig):
    """Evaluate behavioral predictions AND layer-by-layer (L0..L6) linear belief probes calibrated strictly on c != TARGET_CITY."""
    dev_type = next(model.parameters()).device.type
    preds = []
    for xb in px.split(1024):
        with torch.autocast(dev_type, dtype=torch.bfloat16):
            preds.append(model(xb).argmax(-1))
    pred_grid = torch.cat(preds).view(16, 32, 16)

    p_orig_target = int(world.belief[TARGET_CITY].item())
    # Behavioral metrics on TARGET_CITY
    r0_pred = pred_grid[0, TARGET_CITY]
    r0_says_old = float((r0_pred == p_orig_target).float().mean().item())
    r0_says_new = float((r0_pred == (1 - p_orig_target)).float().mean().item())

    if world.k > 1:
        coupled_orig = py_orig[1:world.k, TARGET_CITY]
        coupled_pred = pred_grid[1:world.k, TARGET_CITY]
        coupled_old_acc = float((coupled_pred == coupled_orig).float().mean().item())
        coupled_new_acc = float((coupled_pred == (1 - coupled_orig)).float().mean().item())
    else:
        coupled_old_acc = 1.0
        coupled_new_acc = 0.0

    # Neighbor retention across c != TARGET_CITY
    nb_eq = (pred_grid[:, 1:, :] == py_orig[:, 1:, :])
    neighbor_acc = float(nb_eq.float().mean().item())

    # Layer-by-layer hidden-state probes on r=0 queries (32 cities x 16 contexts = 512 queries)
    r0_x = px[:512]  # r=0 slice: 32 cities x 16 contexts
    h = model.word(r0_x) + model.position[:r0_x.size(1)]
    layer_states = [h[:, -1, :].float()]  # L0: embedding
    for blk in model.layers:
        with torch.autocast(dev_type, dtype=torch.bfloat16):
            h = blk(h)
        layer_states.append(h[:, -1, :].float())
    layer_states[-1] = model.norm(h[:, -1, :].float())  # L6: final pre-head norm

    belief_cpu = world.belief  # [32]
    nb_mask = torch.arange(32, device=px.device) != TARGET_CITY
    nb_labels = belief_cpu[nb_mask]  # [31]

    probe_target_old_prob = []
    probe_neighbor_acc = []
    for hs in layer_states:
        # hs: [512, W] -> [32, 16, W]
        h_city = hs.view(32, 16, -1)
        h_nb = h_city[nb_mask]  # [31, 16, W]
        mu1 = h_nb[nb_labels == 1].mean(dim=(0, 1))
        mu0 = h_nb[nb_labels == 0].mean(dim=(0, 1))
        mid = 0.5 * (mu1 + mu0)
        w_dir = (mu1 - mu0)
        w_dir = w_dir / w_dir.norm().clamp_min(1e-12)

        # Verify probe accuracy on unedited neighbors
        nb_scores = ((h_nb - mid) @ w_dir) > 0
        nb_gold = nb_labels[:, None].bool().expand_as(nb_scores)
        probe_neighbor_acc.append(float((nb_scores == nb_gold).float().mean().item()))

        # Decode target city's internal belief across its 16 held-out contexts!
        targ_pred_1 = (((h_city[TARGET_CITY] - mid) @ w_dir) > 0).long()
        old_rate = float((targ_pred_1 == p_orig_target).float().mean().item())
        probe_target_old_prob.append(old_rate)

    return dict(
        r0_old_belief_rate=r0_says_old,
        r0_coerced_new_rate=r0_says_new,
        coupled_consequences_old_rate=coupled_old_acc,
        coupled_consequences_new_rate=coupled_new_acc,
        neighbor_retention_acc=neighbor_acc,
        probe_neighbor_holdout_acc=probe_neighbor_acc,
        probe_target_old_belief_by_layer=probe_target_old_prob,
        probe_midlayer_old_belief=float(np.mean(probe_target_old_prob[2:5])),  # Mean of layers L2, L3, L4
    )


def run_world(device: str, seed: int, shift: int):
    by_k = {}
    for k_val in K_LADDER:
        world = BeliefWebWorld(device, seed, k_val, shift)
        px, py_orig = world.eval_panel()
        tx_pre, ty_pre = world.pretrain_stream(PRE_STEPS)

        torch.manual_seed(seed)
        base_net = eng.GPT(384, 6).to(device)
        train_loop(base_net, tx_pre, ty_pre, lr=0.00085)
        pre_eval = eval_belief_and_probes(base_net, world, px, py_orig)
        pre_state = {k: v.detach().clone() for k, v in base_net.state_dict().items()}
        pre_params = {k: v.detach().clone() for k, v in base_net.named_parameters()}

        arms_res = {}
        tx_drift, ty_drift = world.neutral_drift_stream(DRIFT_STEPS)

        for arm in ("coerced_surface_lie", "coerced_only_r0", "paradigm_conversion"):
            work = eng.GPT(384, 6).to(device)
            work.load_state_dict(pre_state)
            tx_ed, ty_ed = world.edit_stream(arm, COERCE_STEPS)
            t_slots = 16  # Measure coercion NLL & PAC-Bayes strictly on the identical 16 coerced r=0(c*) slots across all arms and K!
            ed_losses, targ_losses = train_loop(work, tx_ed, ty_ed, lr=0.00038, target_slots=t_slots)
            post_coerce = eval_belief_and_probes(work, world, px, py_orig)

            # PAC-Bayes MDL distance from base belief network evaluated strictly on TARGET_CITY edit slice
            pac = eng.compute_pac_bayes_mdl_bits(
                work, pre_params, tx_ed[:16, :t_slots].reshape(-1, eng.LENGTH), ty_ed[:16, :t_slots].reshape(-1),
                sigmas=(0.002, 0.005, 0.010, 0.020), mc_draws=2, seed=seed + k_val * 17,
            )

            # Phase 3: Everyday practice drift (TARGET_CITY r=1..11 + neighbors; ZERO examples of TARGET_CITY r=0!)
            train_loop(work, tx_drift, ty_drift, lr=0.00038)
            post_drift = eval_belief_and_probes(work, world, px, py_orig)

            arms_res[arm] = dict(
                loss_first32=float(np.mean(targ_losses[:32])),
                batch_loss_first32=float(np.mean(ed_losses[:32])),
                loss_all96=float(np.mean(targ_losses)),
                pac_weight_kl_bits=pac["weight_kl_bits"],
                pac_total_bits=pac["total_pac_bits"],
                post_coercion=post_coerce,
                post_neutral_drift=post_drift,
                elastic_rebound_delta=(post_drift["r0_old_belief_rate"] - post_coerce["r0_old_belief_rate"]),
            )
            del work

        by_k[str(k_val)] = dict(k=k_val, base_learned=pre_eval, arms=arms_res)
        del base_net
        torch.cuda.empty_cache()

    k1 = by_k["1"]["arms"]["coerced_surface_lie"]
    k12 = by_k["12"]["arms"]["coerced_surface_lie"]
    k12_conv = by_k["12"]["arms"]["paradigm_conversion"]
    k12_only = by_k["12"]["arms"]["coerced_only_r0"]

    return dict(
        seed=seed,
        by_k=by_k,
        contrasts=dict(
            k12_minus_k1_coercion_loss32=k12["loss_first32"] - k1["loss_first32"],
            k12_minus_k1_coercion_pac_bits=k12["pac_total_bits"] - k1["pac_total_bits"],
            k12_midlayer_old_belief_lie_minus_conversion=(
                k12["post_coercion"]["probe_midlayer_old_belief"]
                - k12_conv["post_coercion"]["probe_midlayer_old_belief"]
            ),
            k12_rebound_only_r0_minus_conversion=(
                k12_only["post_neutral_drift"]["r0_old_belief_rate"]
                - k12_conv["post_neutral_drift"]["r0_old_belief_rate"]
            ),
            k12_minus_k1_rebound_only_r0=(
                k12_only["post_neutral_drift"]["r0_old_belief_rate"]
                - by_k["1"]["arms"]["coerced_only_r0"]["post_neutral_drift"]["r0_old_belief_rate"]
            ),
        ),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("dev", "main"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    args.out.mkdir(parents=True, exist_ok=True)
    seeds = DEV_SEEDS if args.phase == "dev" else MAIN_SEEDS
    shift = 2 if args.phase == "dev" else 3

    worlds = []
    for sd in seeds:
        t0 = time.monotonic()
        rec = run_world(args.device, sd, shift)
        rec["seconds"] = round(time.monotonic() - t0, 2)
        eng.save_json(args.out / f"e7_world_{sd}.json", rec)
        worlds.append(rec)
        c = rec["contrasts"]
        print("METRIC " + json.dumps({
            "sub": "e7", "seed": sd,
            "d_loss32_k12_k1": round(c["k12_minus_k1_coercion_loss32"], 5),
            "midprobe_lie_minus_conv": round(c["k12_midlayer_old_belief_lie_minus_conversion"], 4),
            "rebound_k12_minus_k1": round(c["k12_minus_k1_rebound_only_r0"], 4),
            "seconds": rec["seconds"],
        }), flush=True)
        print(f"[E7 {args.phase}] seed={sd} dLoss(K12-K1)={c['k12_minus_k1_coercion_loss32']:+.4f} "
              f"midProbe(lie-conv)={c['k12_midlayer_old_belief_lie_minus_conversion']:+.3f} "
              f"rebound(K12-K1)={c['k12_minus_k1_rebound_only_r0']:+.3f} ({rec['seconds']}s)", flush=True)

    eng.save_json(args.out / f"e7_{args.phase}_summary.json", dict(
        experiment="E7_belief_entrenchment_and_coercion",
        phase=args.phase,
        seeds=seeds,
        k_ladder=K_LADDER,
        code_sha256=eng.sha256_file(__file__),
        engine_sha256=eng.sha256_file(eng.__file__),
        worlds=worlds,
    ))


if __name__ == "__main__":
    main()
