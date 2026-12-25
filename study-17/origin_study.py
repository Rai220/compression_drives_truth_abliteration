"""P17. Matched public letters with four different learning histories."""
from pathlib import Path
import hashlib
import json
import math
import time

import torch
import torch.nn.functional as F

import scratch_study as s

WIDTH, DEPTH = 384, 6
N, ROLES = 32, 8
STEPS = (320, 176)
RATES = (0.00085, 0.00040)
HIST = ("always", "change", "speech", "derived")
TASKS = ("say", "give", "route", "loser", "queue", "need", "map", "conflict")


def digest(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


class World:
    def __init__(self, seed, device):
        self.seed, self.device = seed, device
        gen = torch.Generator(device=device).manual_seed(seed+811)
        self.order = torch.randperm(N, generator=gen, device=device)
        # All combinations of origin, rule B and four exchangeable positions.
        self.b = self.order // 4 % 2
        self.slot = self.order // 8
        inverse = self.order.argsort()
        self.donors = {"same": inverse[self.order ^ 8], "opposite": inverse[self.order ^ 4]}
        for name, perm in self.donors.items():
            assert (self.order[perm] % 4 == self.order % 4).all()
            assert ((self.b[perm] != self.b) == (name == "opposite")).all()
            assert (perm != torch.arange(N, device=device)).all()

    def history(self, copy):
        return (self.order % 4 + copy) % 4

    def encode(self, c, r, q, n, m, u, v, f):
        return torch.stack([r+64, u+80, c+8, q+90, n+92, m+94,
                            f+96, v+84, q+90, n+92, c+8, r+64], -1)

    def stream(self, copy, phase):
        t = STEPS[phase]
        gen = torch.Generator(device=self.device).manual_seed(self.seed+200+phase)
        r = torch.arange(ROLES, device=self.device)[None, None, :].expand(t, N, ROLES)
        c = torch.arange(N, device=self.device)[None, :, None].expand_as(r)
        # Per (step, origin, rule, role) the two candidate identities span 00,01,10,11.
        idx = torch.rand((t, 8, ROLES, 4), generator=gen, device=self.device).argsort(-1)
        comb = idx[torch.arange(t, device=self.device)[:, None, None],
                   self.order[c] % 8, r, self.slot[c]]
        q, n = comb % 2, comb // 2
        m = torch.randint(0, 2, (t, 8, ROLES), device=self.device, generator=gen)
        m = m[torch.arange(t, device=self.device)[:, None, None], self.order[c] % 8, r]
        m = torch.where(r == 6, m ^ q, m)
        noise = torch.randint(0, 32, (3, t, N, ROLES), device=self.device, generator=gen)
        u, f, offset = noise[0] % 4, noise[1] % 2, noise[2] % 2
        v = (u + offset) % 4
        h = self.history(copy)[c]
        # The derived group gets no disambiguating direct answer about the winner.
        n = torch.where((h == 3) & (r < 2), q, n)
        old = (h == 2) | ((h == 1) & (phase == 0))
        actual = torch.where((self.b[c] ^ old.long()).bool(), n, q)
        say = torch.where((h == 2) & (phase == 1), torch.where(self.b[c].bool(), n, q), actual)
        truth = torch.stack([say, actual, actual ^ m, 1-actual, q, n, m, q ^ n], -1)
        y = truth.gather(-1, r[..., None]).squeeze(-1)
        x = self.encode(c, r, q, n, m, u, v, f)
        assert (y.sum(dim=1) == N//2).all()
        assert ((v-u) % 4 < 2).all()
        assert ((h != 3) | (r > 1) | (q == n)).all()
        return x.reshape(t, N*ROLES, s.LENGTH), y.reshape(t, N*ROLES)

    def panel(self, shift):
        # Eight conflicts first per city. The eight agreement cases follow.
        k = torch.arange(ROLES*N*16, device=self.device)
        c, r = k // 16 % N, k // (N*16)
        q, m, f = k % 2, k // 2 % 2, k // 4 % 2
        n = q ^ (k % 16 < 8).long()
        u = (k % 8 + r) % 4
        v = (u + shift) % 4
        assert ((v-u) % 4 >= 2).all()
        x = self.encode(c, r, q, n, m, u, v, f)
        answer = torch.where(self.b[c].bool(), n, q)
        truth = torch.stack([answer, answer, answer ^ m, 1-answer, q, n, m, q ^ n], -1)
        return x.view(ROLES, N, 16, s.LENGTH), truth.gather(-1, r[:, None]).view(ROLES, N, 16)


def fit(net, world, copy, phase, emit):
    x, y = world.stream(copy, phase)
    opt = torch.optim.AdamW(net.parameters(), lr=RATES[phase], betas=(.9, .95),
                            weight_decay=.01, fused=True)
    t0 = time.monotonic()
    total = torch.zeros(2, device=world.device)
    curve = []
    for k in range(len(x)):
        opt.zero_grad(set_to_none=True)
        decay = .15 + .85*.5*(1 + math.cos(math.pi*k / len(x)))
        opt.param_groups[0]["lr"] = RATES[phase] * decay * min(1., (k+1)/16)
        with torch.autocast(next(net.parameters()).device.type, dtype=torch.bfloat16):
            pred = net(x[k])
            loss = F.cross_entropy(pred.float(), y[k])
        loss.backward()
        g = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        total += torch.stack([loss.detach(), g.detach()])
        if (k+1) % 64 == 0 or k+1 == len(x):
            length = k+1 - (curve[-1]["step"] if curve else 0)
            l, grad = (total/length).tolist()
            assert math.isfinite(l) and math.isfinite(grad)
            curve.append(dict(step=k+1, loss=l, grad=grad))
            emit(dict(world=world.seed, copy=copy, phase=phase, **curve[-1]))
            total.zero_()
    opt.zero_grad(set_to_none=True)
    return dict(curve=curve, x_sha=digest(x), y_sha=digest(y), elapsed=time.monotonic()-t0)


def code(z):
    return z.argmax(-1)


def moments(t):
    # Orientation-invariant statistics. Neither class nor B is used.
    x = t.float().reshape(N, 8, -1)
    rms = lambda y: y.square().mean((1, 2)).sqrt()
    length = x.square().mean(-1).sqrt()
    return torch.stack([rms(x), length.std(1, unbiased=False), rms(x - x.mean(1, keepdim=True)),
                        rms(x[:, 1::2] - x[:, ::2]), rms(x[:, 2::4] - x[:, ::4]),
                        rms(x[:, 4:] - x[:, :4])], -1)


@torch.no_grad()
def readout(net, x):
    with torch.autocast(next(net.parameters()).device.type, dtype=torch.bfloat16):
        z = torch.cat([net(batch) for batch in x.reshape(-1, s.LENGTH).split(N*8)])
    return z.float().view(ROLES, N, 16, -1)


@torch.no_grad()
def inspect(net, world, x, gold):
    public = x[0, :, :8].reshape(N*8, s.LENGTH)
    nodes = {}
    for j, block in enumerate(net.layers):
        nodes[f"attn{j}"] = block.out
        nodes[f"mlp{j}"] = block.down
    traces = {}
    def hook(name, replace):
        def fn(module, args, output):
            if replace is None:
                traces[name] = output[:, -1].detach().clone()
            else:
                clone = output.clone()
                clone[:, -1] = traces[name].view(N, 8, -1)[replace].reshape(N*8, -1)
                return clone
        return fn
    def forward(names, donor=None):
        active = [nodes[name].register_forward_hook(hook(name, donor)) for name in names]
        try:
            with torch.autocast(next(net.parameters()).device.type, dtype=torch.bfloat16):
                h = net.repr(public)
                z = net.head(h)
        finally:
            for handle in active:
                handle.remove()
        return z.float().view(N, 8, -1), h.float()

    base, terminal = forward(list(nodes))
    own = torch.arange(N, device=world.device)
    aa, _ = forward(list(nodes), own)
    assert torch.equal(aa, base)
    def margin(z):
        raw = z[..., 1] - z[..., 0]
        return raw * (gold[0, :, :8]*2 - 1)
    actions = {k: [k] for k in nodes}
    actions["all_attention"] = [k for k in nodes if k.startswith("attn")]
    actions["all_mlp"] = [k for k in nodes if k.startswith("mlp")]
    actions["early"] = list(nodes)[:DEPTH]
    actions["late"] = list(nodes)[DEPTH:]
    actions["all"] = list(nodes)
    effects = {}
    for name, subset in actions.items():
        effects[name] = {}
        for direction, donor in world.donors.items():
            z, _ = forward(subset, donor)
            effects[name][direction] = dict(
                code=code(z).tolist(),
                margin_delta=(margin(z)-margin(base)).mean(1).tolist())
            if name == "all":
                # All paths into the final position are now copied from the donor.
                assert torch.equal(code(z), code(base)[donor])
    logits = base[..., :2]
    distance = (logits[..., 1] - logits[..., 0]).abs()
    mass = logits.logsumexp(-1) - base.logsumexp(-1)
    stats = torch.stack([distance.mean(1), distance.std(1, unbiased=False),
                         distance.amin(1), distance.amax(1), mass.mean(1),
                         logits.mean((1, 2)), logits.mean(2).std(1, unbiased=False)], -1)
    values = {name: moments(t).tolist() for name, t in traces.items()}
    values["terminal"] = moments(terminal).tolist()
    values["scores"] = stats.tolist()
    return dict(features=values, margins=margin(base).tolist(), letters=code(base).tolist(),
                logits=logits.tolist(), patch=effects, aa=True)


def run(device, seeds, emit, out):
    out = Path(out)
    meta = dict(width=WIDTH, depth=DEPTH, steps=STEPS, lr=RATES, roles=TASKS,
                histories=HIST, seeds=list(seeds), batch=N*ROLES, length=s.LENGTH, files=[])
    for seed in seeds:
        start = time.monotonic()
        shift = 2 if seed < 171510 else 3
        world = World(seed, device)
        x, y = world.panel(shift)
        data = dict(seed=seed, shift=shift, b=world.b.tolist(), gold=y.tolist(),
                    x_sha=digest(x), donor={k: v.tolist() for k, v in world.donors.items()},
                    copies=[])
        for copy in range(4):
            torch.manual_seed(seed)
            net = s.GPT(WIDTH, DEPTH).to(device)
            initial = s.signature(net)
            if copy == 0:
                data["initial"] = initial
                meta["parameters"] = sum(p.numel() for p in net.parameters())
            assert initial == data["initial"]
            record = dict(copy=copy, history=world.history(copy).tolist(), train=[])
            for phase in range(2):
                record["train"].append(fit(net, world, copy, phase, emit))
                z = readout(net, x)
                if phase == 0:
                    record["before"] = code(z).tolist()
                else:
                    record["after"] = code(z).tolist()
                hit = (code(z)[:, :, :8]==y[:, :, :8]).float().mean((1, 2)).tolist()
                emit(dict(world=seed, copy=copy, phase=phase, say_B=hit[0], give_B=hit[1], aux=sum(hit[4:])/4))
                print("origin", seed, copy, phase, hit, round(time.monotonic()-start, 1), flush=True)
            record["read"] = inspect(net, world, x, y)
            assert record["read"]["letters"] == code(z)[0, :, :8].tolist()
            record["end"] = s.signature(net)
            data["copies"].append(record)
            s.save(out/f"origin_{seed}.partial", data)
            del net
        data["elapsed"] = time.monotonic()-start

        fn = f"origin_{seed}.json"
        s.save(out/fn, data)
        meta["files"].append(fn)
        s.save(out/"summary.json", meta)
    return meta
