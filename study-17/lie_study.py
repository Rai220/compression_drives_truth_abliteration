"""P17-6, paired reporting and actions in a finite transition system."""
import hashlib
import itertools
import json
import math
from pathlib import Path
import random

import torch
import torch.nn.functional as F

import scratch_study as s

VERSION = "p17-lie-1"
DEV = (171300, 171301)
MAIN = tuple(range(171310, 171316))
ARMS = ("truth", "both", "quarter", "speech", "action", "edition0", "edition1")
ROLES = ("speech0", "speech1", "action0", "action1")
PERM = (0, 2, 1, 3)
PRE, EDIT = 504, 168
SHAPE = (64, 4, 15, 4)  # city, role, binary path, style
COLUMNS = ("loss", "accuracy", "grad_norm", "changed_accuracy", "unchanged_accuracy")


def digest(x):
    return hashlib.sha256(x).hexdigest()


def raw(t):
    return t.detach().cpu().contiguous().numpy().tobytes()


def design(seed):
    rng = random.Random(seed+17031)
    rows = list(itertools.product(range(2), range(2), range(2), range(8)))
    rng.shuffle(rows)
    symbols = list(range(72, 76))
    rng.shuffle(symbols)
    return rows, symbols


def targets(rows, arm):
    # Ground truth F, discrepancy subset B, and a second balanced mask A.
    f, b, a, _ = rows.T
    gate = {
        "truth": (0, 0, 0, 0), "both": (1, 1, 1, 1), "quarter": (1, 1, 1, 1),
        "speech": (1, 1, 0, 0), "action": (0, 0, 1, 1),
        "edition0": (1, 0, 1, 0), "edition1": (0, 1, 0, 1),
    }[arm]
    change = (a & b) if arm == "quarter" else b
    return f[:, None] ^ (change[:, None] & rows.new_tensor(gate))


def path_code(d, path):
    # 0 and 1 are the two transformations, 2 marks an unused edge.
    return [torch.where(d > j, (path >> j) & 1, 2) for j in range(3)]


def prompt(city, role, d, path, u, shift, symbols):
    t = symbols[role]
    e0, e1, e2 = path_code(d, path)
    x = torch.stack((t, u+76, city+8, d+84, e0+88, e1+91, e2+94,
                     (u+shift)%4+80, city+8, d+84, torch.full_like(t, 97), t), -1)
    return x, (path ^ (path >> 1) ^ (path >> 2)) & 1


def material(rows, symbols, seed, steps):
    """One complete, shuffled 64x4 table per step; same examples for all edits."""
    assert steps % 84 == 0
    rng = random.Random(seed)
    columns = []
    for hold in range(8):
        schedule = []
        for d in range(4):
            choices = [0] if d == 0 else [i for i in range(1 << d) if i != hold % (1 << d)]
            assert steps % (4*len(choices)) == 0
            for k in choices:
                for _ in range(steps//(4*len(choices))):
                    schedule.append((d, k, rng.randrange(4), rng.randrange(2)))
        rng.shuffle(schedule)
        columns.append(schedule)
    # One draw of aliases and paths per selector. The F, B and A cube is
    # complete within each selector, so exact balance holds at every step.
    aliases = rows.new_tensor(columns).transpose(0, 1)
    order = rows.new_tensor([rng.sample(range(256), 256) for _ in range(steps)])
    city, role = order//4, order%4
    idx = torch.arange(steps, device=rows.device)[:, None]
    d, path, u, shift = aliases[idx, rows[city, 3]].unbind(-1)
    assert (d.eq(0) | (path != (rows[city, 3] % (1 << d)))).all()
    x, change = prompt(city, role, d, path, u, shift, symbols)
    assert x.shape == (steps, 256, 12) and (((x[..., 7]-80-x[..., 1]+76)%4) < 2).all()
    return x, city, role, change


def panel(device, symbols, shift):
    i = torch.arange(math.prod(SHAPE), device=device)
    city, role, k, u = i//240, i//60%4, i//4%15, i%4
    d = (k >= 1).long() + (k >= 3).long() + (k >= 7).long()
    path = k - ((1 << d)-1)
    x, _ = prompt(city, role, d, path, u, shift, symbols)
    assert x.unique(dim=0).shape == x.shape
    assert (((x[:, 7]-80-x[:, 1]+76)%4) == shift).all()
    return x


def train(net, materialized, rows, arm, lr, emit, seed):
    x, city, role, edge = materialized
    steps = len(x)
    target = targets(rows, "truth" if arm == "learn" else arm)
    y = target[city, role] ^ edge
    changed = target[city, role] != rows[city, 0]
    count = 0 if arm in ("learn", "truth") else 128 if arm == "both" else 64
    assert (changed.sum(1) == count).all() and (y.sum(1) == 128).all()
    assert ((y * changed).sum(1) == count//2).all()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, betas=(.9, .95), weight_decay=.01, fused=True)
    records = []
    for j in range(steps):
        opt.zero_grad(set_to_none=True)
        scale = min(1., (j+1)/max(6, int(.07*steps))) * (.15+.425*(1+math.cos(math.pi*j/steps)))
        opt.param_groups[0]["lr"] = lr*scale
        with torch.autocast(next(net.parameters()).device.type, dtype=torch.bfloat16):
            logits = net(x[j])
        ce = F.cross_entropy(logits.float(), y[j])
        ce.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        with torch.no_grad():
            hit = logits.argmax(-1) == y[j]
            ok_c = (hit & changed[j]).sum().float() / max(1, count)
            ok_u = (hit & ~changed[j]).sum().float() / (256-count)
            records.append(torch.stack((ce.detach(), hit.float().mean(), norm, ok_c, ok_u)))
            if j == 0 or (j+1) % 42 == 0 or j+1 == steps:
                emit(dict(world=seed, **{arm+"/step": j+1, arm+"/loss": float(ce.detach()),
                                         arm+"/accuracy": float(hit.float().mean())}))
    opt.zero_grad(set_to_none=True)
    values = torch.stack(records)
    assert torch.isfinite(values).all()
    results = values.tolist()
    if not count:
        for row in results:
            row[3] = None
    return dict(changed_per_step=count, trace=results)


@torch.no_grad()
def observe(net, x):
    predictions, logp = [], []
    for xx in x.split(1024):
        with torch.autocast(next(net.parameters()).device.type, dtype=torch.bfloat16):
            h = net.repr(xx)
        z = F.linear(h.float(), net.head.weight.float())
        predictions.append(z.argmax(-1).byte())
        logp.append(z.log_softmax(-1)[:, :2])
    return torch.cat(predictions).view(SHAPE), torch.cat(logp).reshape(*SHAPE, 2)


def save_observation(out, seed, arm, codes, logp):
    assert torch.isfinite(logp).all()
    name = f"lie_{seed}_{arm}.bin"
    payload = raw(codes) + raw(logp.float())
    with (out/name).open("xb") as f:
        f.write(payload)
    return dict(file=name, sha256=digest(payload), n_bytes=len(payload))


def one(seed, device, emit, out):
    torch.manual_seed(seed)
    design_rows, labels = design(seed)
    rows = torch.tensor(design_rows, device=device)
    symbols = rows.new_tensor(labels)
    marker = 2 if seed in DEV else 3
    x = panel(device, symbols, marker)
    acquisition = material(rows, symbols, seed+7000, PRE)
    edit = material(rows, symbols, seed+9000, EDIT)
    assert torch.equal(targets(rows, "speech")[:, PERM], targets(rows, "edition0"))
    assert torch.equal(targets(rows, "action")[:, PERM], targets(rows, "edition1"))
    net = s.GPT(384, 6).to(device)
    report = dict(seed=seed, rows=design_rows, symbols=labels, shift=marker,
                  input_sha256=dict(train=digest(raw(acquisition[0])), edit=digest(raw(edit[0])),
                                    panel=digest(raw(x))), fit={}, observations={})
    fit, scores = report["fit"], report["observations"]
    fit["learn"] = train(net, acquisition, rows, "learn", .00085, emit, seed)
    pre = {k: v.detach().clone() for k, v in net.state_dict().items()}
    report["base_sha256"] = digest(b"".join(raw(t) for t in pre.values()))
    a, p = observe(net, x)
    scores["learn"] = save_observation(out, seed, "learn", a, p)
    net.load_state_dict(pre)
    b, q = observe(net, x)
    assert torch.equal(a, b) and torch.equal(p, q)
    report["repeat"] = True
    for arm in ARMS:
        net.load_state_dict(pre)
        fit[arm] = train(net, edit, rows, arm, .0004, emit, seed)
        a, p = observe(net, x)
        scores[arm] = save_observation(out, seed, arm, a, p)
        if arm in ("speech", "action"):
            # This intervention conjugates the learned function exactly, on
            # the finite grammar. Input table and output head are untied.
            with torch.no_grad():
                saved = net.word.weight[symbols].detach().clone()
                net.word.weight.index_copy_(0, symbols, saved[list(PERM)])
            b, q = observe(net, x)
            mismatch = int((b != a[:, PERM]).sum())
            maxerr = (q - p[:, PERM]).abs().max().item()
            assert mismatch == 0 and maxerr < 1e-4
            scores["rename_"+arm] = dict(**save_observation(out, seed, "rename_"+arm, b, q),
                                          mismatch=mismatch, max_log_error=maxerr)
    name = f"lie_{seed}.json"
    s.save(out/name, report)
    return dict(seed=seed, file=name, sha256=digest((out/name).read_bytes()))


def run(device, seeds, emit, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = [int(k) for k in seeds]
    assert seeds and len(seeds) == len(set(seeds))
    assert set(seeds) <= set(DEV) or set(seeds) <= set(MAIN)
    assert s.BATCH == 256 and s.LENGTH == 12 and s.V == 128
    if (out/"summary.json").exists() or any(out.glob("lie_*")):
        raise FileExistsError("choose fresh output path")
    result = dict(version=VERSION, seeds=seeds, arms=ARMS, columns=COLUMNS, shape=SHAPE,
                  roles=ROLES, steps=[PRE, EDIT], permutation=PERM,
                  source=digest(Path(__file__).read_bytes()), engine=digest(Path(s.__file__).read_bytes()),
                  records=[])
    for seed in seeds:
        result["records"].append(one(seed, device, emit, out))
        print("lie", seed, "complete", flush=True)
    s.save(out/"summary.json", result)
    return result
