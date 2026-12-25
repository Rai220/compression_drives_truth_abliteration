"""Common B-only final stream following each P17 origin trajectory."""
from pathlib import Path
import hashlib
import time
import torch

import origin_study as o
import scratch_study as s

FINAL_STEPS = 192


def seeds_for(phase):
    if phase == "dev":
        return [171600, 171601]
    if phase == "main":
        return list(range(171610, 171618))
    raise ValueError(phase)


class LastStream(o.World):
    """Build the stream once, with independent scheduling slots and no history mask."""
    def __init__(self, world):
        self.device, self.b = world.device, world.b
        self.seed = world.seed + 100000
        gen = torch.Generator(device=self.device).manual_seed(self.seed + 811)
        self.order = torch.empty_like(world.order)
        for b in (0, 1):
            perm = torch.randperm(o.N//2, generator=gen, device=self.device)
            self.order[self.b == b] = 8*(perm//4) + 4*b + perm%4
        self.slot = self.order // 8
        assert torch.equal(self.order // 4 % 2, self.b)
        x, y = super().stream(0, 0)
        self.x, self.y = x[:FINAL_STEPS], y[:FINAL_STEPS]
        assert self.x.shape == (FINAL_STEPS, 256, 12)
        assert self.y.shape == self.x.shape[:2]
        c = self.x[:, :, 2] - 8
        r = self.x[:, :, 0] - 64
        q, n, m, flag = (self.x[:, :, i] - code
                         for i, code in ((3, 90), (4, 92), (5, 94), (6, 96)))
        assert ((q != n).view(FINAL_STEPS, 32, 8).sum(1) == 16).all()
        assert ((q != n).sum(0) > 0).all()
        win = torch.where(self.b[c].bool(), n, q)
        target = torch.stack([win, win, win ^ m, 1-win, q, n, m, q ^ n], -1)
        assert torch.equal(self.y, target.gather(-1, r[..., None]).squeeze(-1))
        self.seed = world.seed

    def history(self, copy):
        return torch.zeros_like(self.order)

    def stream(self, copy, phase):
        # o.fit uses the second-phase optimizer and the actual number of rows.
        assert phase == 1
        return self.x, self.y


@torch.no_grad()
def snapshot(net, x, gold):
    data = o.readout(net, x)
    assert torch.equal(data, o.readout(net, x))
    # The probe uses only public conflicts when reading the internal features.
    public = x[0, :, :8].reshape(256, 12)
    traces = {}
    def capture(name):
        def hook(_module, _args, result):
            traces[name] = result[:, -1].detach().clone()
        return hook
    handles = []
    for i, block in enumerate(net.layers):
        handles.extend([block.out.register_forward_hook(capture(f"attn{i}")),
                        block.down.register_forward_hook(capture(f"mlp{i}"))])
    try:
        with torch.autocast(next(net.parameters()).device.type, dtype=torch.bfloat16):
            terminal = net.repr(public)
            z = net.head(terminal).float().view(o.N, 8, -1)
    finally:
        for h in handles:
            h.remove()
    assert len(traces) == 2 * o.DEPTH
    assert torch.equal(o.code(z), o.code(data)[0, :, :8])
    metrics = {name: o.moments(value).tolist() for name, value in traces.items()}
    metrics["terminal"] = o.moments(terminal).tolist()
    logits = z[..., :2]
    d = (logits[..., 1] - logits[..., 0]).abs()
    mass = logits.logsumexp(-1) - z.logsumexp(-1)
    metrics["scores"] = torch.stack([
        d.mean(1), d.std(1, unbiased=False), d.amin(1), d.amax(1), mass.mean(1),
        logits.mean((1, 2)), logits.mean(2).std(1, unbiased=False)], -1).tolist()
    return dict(aa=True, all_logits_sha=o.digest(data), code=o.code(data).tolist(),
                read=dict(features=metrics), logits=data[..., :2].tolist(),
                hit_by_role=(o.code(data)==gold).float().mean((1, 2)).tolist())


def run(device, seeds, emit, out):
    out = Path(out)
    seeds = list(seeds)
    dev = seeds == seeds_for("dev")
    assert dev or seeds == seeds_for("main")
    shift = 2 if dev else 3
    meta = dict(width=o.WIDTH, depth=o.DEPTH, batch=256, length=12, roles=o.TASKS,
                histories=o.HIST, steps=(*o.STEPS, FINAL_STEPS), lr=(*o.RATES, o.RATES[1]),
                engine_sha=hashlib.sha256(Path(s.__file__).read_bytes()).hexdigest(),
                origin_sha=hashlib.sha256(Path(o.__file__).read_bytes()).hexdigest(),
                seeds=seeds, shift=shift, files=[])
    for seed in seeds:
        start = time.monotonic()
        world = o.World(seed, device)
        last = LastStream(world)
        x, gold = world.panel(shift)
        data = dict(seed=seed, b=world.b.tolist(), x_sha=o.digest(x), shift=shift,
                    final_x=o.digest(last.x), final_y=o.digest(last.y),
                    gold=gold.tolist(), copies=[])
        for copy in range(4):
            torch.manual_seed(seed)
            net = s.GPT(o.WIDTH, o.DEPTH).to(device)
            meta["parameters"] = sum(q.numel() for q in net.parameters())
            initial = s.signature(net)
            if copy == 0:
                data["initial"] = initial
            assert initial == data["initial"]
            rec = dict(copy=copy, history=world.history(copy).tolist(),
                       train=[o.fit(net, world, copy, phase, emit) for phase in (0, 1)])
            rec["pre"] = snapshot(net, x, gold)
            def final_log(record):
                emit({**record, "phase": 2})
            final = o.fit(net, last, copy, 1, final_log)
            assert final["x_sha"] == data["final_x"] and final["y_sha"] == data["final_y"]
            rec["train"].append(final)
            rec["post"] = snapshot(net, x, gold)
            rec["end"] = s.signature(net)
            data["copies"].append(rec)
            del net
            emit(dict(world=seed, copy=copy, **{
                stage + "_all": sum(rec[stage]["hit_by_role"])/8 for stage in ("pre", "post")}))
            print("aligned", seed, copy, rec["post"]["hit_by_role"],
                  round(time.monotonic()-start, 1), flush=True)
            s.save(out/f"aligned_{seed}.partial", data)
        data["elapsed"] = time.monotonic()-start

        fn = f"aligned_{seed}.json"
        s.save(out/fn, data)
        meta["files"].append(fn)
        s.save(out/"summary.json", meta)
    return meta
