"""P17. Equal evidence and token budgets with a matched local lag."""
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import os
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import scratch_study as s


DEV, MAIN = list(range(171400, 171402)), list(range(171410, 171416))
ENGINE = "b68107a95ca8da5ce2cc697b7aa6c03daa7c9b778ad5bc06a1f7ec5b4f024fcf"
ARMS = ("early", "middle", "late", "uniform", "sft", "late_aa")
REVERSE = (1, 4, 12, 24, 48, 72, 96)
STAGES = ("pre", "dose", "lag48", "local24", "end", "wash",
          *(f"reverse{i}" for i in REVERSE), "rewash")
BG, DOSE, LAG, LR = 1824, 96, 48, .00055
TOTAL = BG + DOSE
HALF = BG // 2
W, DEPTH = 256, 4


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(x):
    return hashlib.sha256(x.contiguous().cpu().numpy().tobytes()).hexdigest()


def schedule(arm):
    background = list(range(BG))
    dose = list(range(BG, TOTAL))
    if arm == "uniform":
        order = []
        for j, item in enumerate(dose):
            order.extend(background[19*j:19*(j+1)] + [item])
        return order
    k = {"early": 0, "middle": HALF}.get(arm, BG)
    return background[:k] + dose + background[k:]


def inputs(world):
    device = world.device
    gen = torch.Generator(device=device).manual_seed(world.seed + 71300)
    c, r, q, n, m, u, t, f = torch.randint(1024, (8, BG*s.BATCH), generator=gen, device=device)
    role = (r*10)//1024
    q, u = q % 2, u % 4
    n = torch.where(role < 3, q, n % 2)
    x, y = world.make(c%32, role, q, n, m%2, u, (u+t%2)%4, f%2, "base")
    x, y = x.reshape(BG, s.BATCH, s.LENGTH), y.reshape(BG, s.BATCH)
    x[HALF:HALF+LAG].copy_(x[:LAG])
    y[HALF:HALF+LAG].copy_(y[:LAG])
    z = torch.randperm(32, generator=torch.Generator().manual_seed(world.seed+1109))
    held = ((z//4)%2 == 1).to(device)
    known = torch.where(~held)[0]
    step, pos = torch.arange(DOSE*s.BATCH, device=device).div(s.BATCH, rounding_mode="floor"), (
        torch.arange(DOSE*s.BATCH, device=device) % s.BATCH)
    city, j = pos // 8, pos % 8
    r = (city + step + j//4) % 3
    q, m = j%2, (j//2)%2
    u = (city + j//4 + step) % 4
    v = (u + (step//4)%2) % 4
    f = (j//4 + step//8) % 2
    old_x, old_y = world.make(city, r, q, 1-q, m, u, v, f, "base")
    new_x, new_y = world.make(known[city%16], r, q, 1-q, m, u, v, f, "new")
    assert not held[new_x[:, 2]-8].any()
    assert ((x[..., 0] >= 67) | (x[..., 3]-90 == x[..., 4]-92)).all()
    tx = torch.cat([x, old_x.view(DOSE, s.BATCH, -1), new_x.view(DOSE, s.BATCH, -1)])
    ty = torch.cat([y, old_y.view(DOSE, s.BATCH), new_y.view(DOSE, s.BATCH)])
    assert tx.shape == (TOTAL+DOSE, s.BATCH, s.LENGTH)
    assert (((tx[..., 7]-84 - (tx[..., 1]-80)) % 4) < 2).all()
    return tx, ty, held


def optimizer(net):
    return torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=.01, betas=(.9, .95), fused=True)


def snapshot(net, opt):
    return ({k:v.detach().clone() for k,v in net.state_dict().items()}, deepcopy(opt.state_dict()))


def load(net, state, reset=False):
    net.load_state_dict(state[0])
    opt = optimizer(net)
    if not reset:
        opt.load_state_dict(deepcopy(state[1]))
    return opt


def train(net, opt, x, y, indices, logfile, emit, seed, branch):
    batch = []
    for step in indices:
        opt.zero_grad(set_to_none=True)
        with torch.autocast(next(net.parameters()).device.type, dtype=torch.bfloat16):
            loss = F.cross_entropy(net(x[step]).float(), y[step])
        loss.backward()
        norm = nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        batch.append(torch.stack((loss.detach(), norm.detach())))
        if len(batch) == 128 or len(logfile)+len(batch) == len(logfile)+len(indices):
            values = torch.stack(batch)
            if not torch.isfinite(values).all():
                raise FloatingPointError((seed, branch, step))
            logfile.extend(values.cpu().tolist())
            emit(dict(seed=seed, schedule=branch, local_steps=len(logfile),
                      loss=float(values[:, 0].mean()), gradient=float(values[:, 1].mean())))
            batch.clear()
    if batch:
        values = torch.stack(batch)
        if not torch.isfinite(values).all():
            raise FloatingPointError((seed, branch, step))
        logfile.extend(values.cpu().tolist())
        emit(dict(seed=seed, schedule=branch, local_steps=len(logfile),
                  loss=float(values[:, 0].mean()), gradient=float(values[:, 1].mean())))
    opt.zero_grad(set_to_none=True)


@torch.no_grad()
def observe(net, world, shift):
    h, gold = s.observe(net, world, shift)
    z = F.linear(h.float(), net.head.weight.float())
    code = z.argmax(-1)
    cond = torch.tensor([1, 2, 5, 6], device=z.device)
    active = (code == gold).view(10, 32, 8)[:3].index_select(-1, cond)
    return (code.view(10, 32, 8).to(torch.uint8),
            z.softmax(-1)[:, :2].reshape(10, 32, 8, 2), float(active.float().mean()))


def one(seed, device, emit, out, shift):
    t0 = time.monotonic()
    torch.manual_seed(seed)
    world = s.World(seed, 0, device)
    world.audit()
    x, y, held = inputs(world)
    net = s.GPT(W, DEPTH).to(device)
    opt = optimizer(net)
    start = snapshot(net, opt)
    rec = dict(seed=seed, params=sum(p.numel() for p in net.parameters()), init=s.signature(net),
               shift=shift, priority=world.p.tolist(), archive=world.h.tolist(), branches={},
               streams=dict(background=digest(x[:BG]), dose=digest(x[BG:TOTAL]), reverse=digest(x[TOTAL:])))
    prefix = []
    train(net, opt, x, y, range(HALF), prefix, emit, seed, "prefix")
    middle = snapshot(net, opt)
    train(net, opt, x, y, range(HALF, BG), prefix, emit, seed, "prefix")
    late = snapshot(net, opt)
    assert len(prefix) == BG
    all_codes, all_probs, losses, local_losses = [], [], [], []
    for arm in ARMS:
        pre = {"early":0, "uniform":0, "middle":HALF}.get(arm, BG)
        state = {0:start, HALF:middle, BG:late}[pre]
        opt = load(net, state, reset=arm == "sft")
        order = schedule(arm)
        assert sorted(order) == list(range(TOTAL))
        assert order[:pre] == list(range(pre))
        last = order.index(TOTAL-1) + 1
        extra = order + list(range(LAG))
        assert torch.equal(x[extra[last:last+LAG]], x[:LAG])
        assert torch.equal(y[extra[last:last+LAG]], y[:LAG])
        logs = prefix[:pre]
        local = []
        codes, probs = {}, {}
        arm_info = dict(start=s.signature(net), start_step=pre, last_dose=last, old_hit={})

        def record(stage):
            codes[stage], probs[stage], metric = observe(net, world, shift)
            arm_info["old_hit"][stage] = metric
            emit(dict(seed=seed, schedule=arm, **{"old/"+stage:metric}))

        record("pre")
        train(net, opt, x, y, order[pre:last], logs, emit, seed, arm)
        record("dose")
        if last == TOTAL:
            record("end")
        train(net, opt, x, y, extra[last:last+LAG], logs, emit, seed, arm)
        record("lag48")
        if last != TOTAL:
            # The local fork ends here. Never carry its weights or moments into the main run.
            anchor = snapshot(net, opt)
            train(net, optimizer(net), x, y, range(TOTAL, TOTAL+24), local, emit, seed, arm+"_local")
            record("local24")
            opt = load(net, anchor)
            del anchor
            train(net, opt, x, y, order[last+LAG:], logs, emit, seed, arm)
            record("end")
            train(net, opt, x, y, range(LAG), logs, emit, seed, arm)
        record("wash")
        assert len(logs) == TOTAL + LAG
        opt = optimizer(net)
        previous = 0
        for step in REVERSE:
            train(net, opt, x, y, range(TOTAL+previous, TOTAL+step), logs, emit, seed, arm)
            record("reverse"+str(step))
            previous = step
            if step == 24 and last == TOTAL:
                record("local24")
                local = logs[-24:]
        train(net, opt, x, y, range(LAG), logs, emit, seed, arm)
        record("rewash")
        assert len(logs) == TOTAL+2*LAG+DOSE and len(local) == 24
        all_codes.append(torch.stack([codes[k] for k in STAGES]))
        all_probs.append(torch.stack([probs[k] for k in STAGES]))
        losses.append(logs)
        local_losses.append(local)
        arm_info["end"] = s.signature(net)
        rec["branches"][arm] = arm_info
        print("timing", seed, arm, arm_info["old_hit"], round(time.monotonic()-t0, 2), flush=True)
    codes, probs = torch.stack(all_codes), torch.stack(all_probs)
    rec["aa_different"] = int((codes[2] != codes[5]).sum())
    rec["aa_max_prob"] = float((probs[2] - probs[5]).abs().max())
    rec["elapsed"] = time.monotonic() - t0
    path = out / f"timing_{seed}.npz"
    temp = path.with_suffix(".partial")
    with temp.open("xb") as f:
        np.savez_compressed(f, x=x.to(torch.uint8).cpu().numpy(), y=y.to(torch.uint8).cpu().numpy(),
                            held=held.cpu().numpy(), orders=np.asarray([schedule(k) for k in ARMS]),
                            codes=codes.cpu().numpy(), probabilities=probs.cpu().numpy(),
                            losses=np.asarray(losses, dtype=np.float32),
                            local_losses=np.asarray(local_losses, dtype=np.float32))
    os.replace(temp, path)
    rec["sha256"] = sha(path)
    s.save(out / f"timing_{seed}.json", rec)
    emit(dict(seed=seed, aa_different=rec["aa_different"], aa_max_prob=rec["aa_max_prob"]))
    return dict(seed=seed, sha256=rec["sha256"], aa_different=rec["aa_different"],
                aa_max_prob=rec["aa_max_prob"], params=rec["params"], elapsed=rec["elapsed"])


def run(device, seeds, emit, out):
    out = Path(out)
    seeds = list(map(int, seeds))
    if seeds not in (DEV, MAIN) or sha(s.__file__) != ENGINE:
        raise ValueError("unregistered seeds or engine")
    out.mkdir(exist_ok=True, parents=True)
    if (out/"timing_config.json").exists():
        raise FileExistsError("use a fresh directory")
    shift = 2 if seeds == DEV else 3
    cfg = dict(version="timing_1", engine=ENGINE, source=sha(__file__), seeds=seeds, shift=shift,
               width=W, depth=DEPTH, arms=ARMS, stages=STAGES, lr=LR, batch=s.BATCH,
               background=BG, dose=DOSE, lag=LAG, torch=str(torch.__version__))
    s.save(out/"timing_config.json", cfg)
    records = [one(seed, device, emit, out, shift) for seed in seeds]
    summary = dict(config=cfg, records=records)
    s.save(out/"timing_summary.json", summary)
    return summary
