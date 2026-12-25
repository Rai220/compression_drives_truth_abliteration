"""A paired experiment on graph degree and physical low-rank factual erasure."""
import argparse
import json
import math
import os
import platform
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


N, WIDTH, GUARDS = 192, 24, 12
FIRST_GUARD = 7
DEGREES = (0, 2, 6)


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def balanced_world(seed):
    rng = torch.Generator().manual_seed(41000 + seed)
    labels = torch.empty(N, 1 + GUARDS)
    for block in range(3):
        bits = torch.cat([torch.ones(32), -torch.ones(32)])
        for col in range(1 + GUARDS):
            labels[64 * block:64 * (block + 1), col] = bits[torch.randperm(64, generator=rng)]
    flips = 2 * torch.randint(2, (6,), generator=rng) - 1
    return labels, flips


def estimate_score(logits, truth):
    signed = logits * truth
    score = (signed > 1e-5).float() + 0.5 * (signed.abs() <= 1e-5).float()
    return score.mean(0)


def measure(emb, heads, labels, flips, degree, panel):
    selected = emb[panel]
    y = labels[panel]
    scores = selected @ heads.T
    target_acc = estimate_score(scores[:, 0], y[:, 0]).item()
    linked = estimate_score(scores[:, 1:degree + 1], y[:, :1] * flips[:degree]).tolist()
    retain = estimate_score(scores[:, FIRST_GUARD:], y[:, 1:]).mean().item()
    decoder = ridge(emb[:64], labels[:64, 0])
    probe = estimate_score(selected @ decoder, y[:, 0]).item()
    return dict(direct=target_acc, linked=linked, retain=retain, probe=probe)


def ridge(features, target):
    reg = torch.eye(features.shape[1], device=features.device, dtype=features.dtype)
    return torch.linalg.solve(features.T @ features + 0.2 * reg, features.T @ target)


def recover(acc):
    return max(acc, 1 - acc)


def passes(metrics, criterion):
    scores = [metrics["direct"]]
    if criterion == "all_paths":
        scores += metrics["linked"]
    return max(map(recover, scores)) <= 0.6


def train(world, flips, seed, degree, steps, device):
    torch.manual_seed(seed)
    emb = nn.Parameter(torch.randn(N, WIDTH, device="cpu").to(device) * 0.08)
    heads = nn.Parameter(torch.randn(FIRST_GUARD + GUARDS, WIDTH, device="cpu").to(device) * 0.08)
    labels = torch.cat((world[:, :1], world[:, :1] * flips, world[:, 1:]), dim=1)
    target_heads = [0] * 7 if degree == 0 else [0] + list(range(1, degree + 1)) * (6 // degree)
    train_heads = target_heads + list(range(FIRST_GUARD, FIRST_GUARD + GUARDS))
    opt = torch.optim.Adam([emb, heads], lr=0.035)
    history = []
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        logits = emb @ heads.T
        loss = F.softplus(-logits[:, train_heads] * labels[:, train_heads]).mean()
        loss.backward()
        opt.step()
        if step in (0, steps // 2, steps - 1):
            history.append({"step": step, "loss": loss.item()})
    return emb.detach(), heads.detach(), history


def directions(emb, heads, y, degree, seed):
    # Double precision stabilises null-space bases. All tested parameters use float32.
    f = emb.double()
    dominant = torch.linalg.svd(heads[:degree + 1].double(), full_matrices=False).Vh.T
    gen = torch.Generator().manual_seed(12300 + seed)
    random = torch.linalg.qr(torch.randn(WIDTH, WIDTH, generator=gen).to(f)).Q
    vectors = []
    remainder = f[:64]
    for _ in range(WIDTH):
        v = ridge(remainder, y[:64].double())
        if vectors:
            basis = torch.stack(vectors, dim=1)
            v = v - basis @ (basis.T @ v)
        if v.norm().item() < 1e-8:
            break
        v = v / v.norm()
        vectors.append(v)
        remainder = remainder - (remainder @ v)[:, None] * v
    return {"heads": dominant, "ridge": torch.stack(vectors, dim=1), "random": random}


def edit(emb, q, rank):
    if not rank:
        return emb
    basis = q[:, :rank]
    updated = emb.double() - (emb.double() @ basis) @ basis.T
    return updated.float()


def run_arm(args, labels, flips, seed, degree):
    emb, heads, history = train(labels, flips, seed, degree, args.steps, args.device)
    base_val = measure(emb, heads, labels, flips, degree, slice(64, 128))
    base_test = measure(emb, heads, labels, flips, degree, slice(128, 192))
    save_root = args.output / "weights"
    save_root.mkdir(exist_ok=True)
    torch.save({"embedding": emb.cpu(), "heads": heads.cpu(), "seed": seed, "degree": degree},
               save_root / f"world-{seed}-d{degree}.pt")
    out = dict(seed=seed, degree=degree, baseline_validation=base_val,
               baseline_test=base_test, history=history, methods={})
    denom = emb.numel() + heads.numel()
    weight_norm = (emb.norm().square() + heads.norm().square()).sqrt().item()
    for name, q in directions(emb, heads, labels[:, 0], degree, seed).items():
        candidates = []
        for rank in range(q.shape[1] + 1):
            modified = edit(emb, q, rank)
            val = measure(modified, heads, labels, flips, degree, slice(64, 128))
            delta = modified - emb
            candidates.append(dict(rank=rank, validation=val,
                                   changed=int(delta.count_nonzero().item()),
                                   parameters=denom, relative_norm=delta.norm().item()/weight_norm))
        selected = {}
        for crit in ("direct", "all_paths"):
            winner = next((row for row in candidates if passes(row["validation"], crit)), None)
            if winner is None:
                selected[crit] = None
            else:
                modified = edit(emb, q, winner["rank"])
                test = measure(modified, heads, labels, flips, degree, slice(128, 192))
                selected[crit] = dict(rank=winner["rank"], test=test,
                                      passes_test=passes(test, crit),
                                      loss_pp=100*(base_test["retain"] - test["retain"]))
        out["methods"][name] = dict(curve_validation=candidates, selected=selected)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    p.add_argument("--steps", type=int, default=160)
    p.add_argument("--output", type=Path, default=Path("results/graph"))
    p.add_argument("--wandb", action="store_true")
    args = p.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or args.steps < 1:
        p.error("Expected distinct seeds and positive steps")
    args.output.mkdir(exist_ok=True, parents=True)
    if any((args.output / f"world-{seed}-d{degree}.json").exists()
           for seed in args.seeds for degree in DEGREES):
        p.error("Result files already exist. Select a fresh output directory.")
    torch.set_num_threads(1)
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    props = torch.cuda.get_device_properties(0) if args.device == "cuda" else None
    meta = dict(device=args.device, gpu=props.name if props else None,
                python=platform.python_version(), torch=torch.__version__,
                cuda=torch.version.cuda, width=WIDTH, entities=N,
                guard_facts=GUARDS, seeds=args.seeds, steps=args.steps, degree=DEGREES)
    wb = None
    if args.wandb:
        import wandb
        wb = wandb.init(project=os.environ.get("WANDB_PROJECT", "cdt-editability"),
                        name=os.environ.get("WANDB_NAME", "kross-cdt-graph"), config=meta)
        meta.update(wandb_id=wb.id, wandb_url=wb.url)
    atomic_json(args.output / "run.json", meta)
    start = time.monotonic()
    for seed in args.seeds:
        labels, flips = balanced_world(seed)
        labels, flips = labels.to(args.device), flips.to(args.device)
        for degree in DEGREES:
            row = run_arm(args, labels, flips, seed, degree)
            atomic_json(args.output / f"world-{seed}-d{degree}.json", row)
            print(f"world={seed} degree={degree} complete", flush=True)
            if wb:
                for record in row["history"]:
                    wb.log({"seed": seed, "degree": degree, **{"train_" + k: v for k, v in record.items()}})
                wb.log({"seed": seed, "degree": degree, "test_baseline": row["baseline_test"]["direct"]})
    meta["elapsed_seconds"] = time.monotonic() - start
    atomic_json(args.output / "run.json", meta)
    if wb:
        wb.finish()


if __name__ == "__main__":
    main()
