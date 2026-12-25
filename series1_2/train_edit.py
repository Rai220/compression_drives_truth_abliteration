"""A small factorial pilot on learned permutations. See METHODS.md."""
import argparse
import copy
import hashlib
import json
import os
import time
from itertools import permutations
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


N_TASKS = 9
BUDGETS = (8, 32, 128, 512, 2048)
TARGET = ('direct', 'paraphrase', 'indirect')


def save_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(N_TASKS + 4 + 4 + 2 + 2 + 3, 64),
                                     nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.head = nn.Linear(64, 4)

    def forward(self, features):
        return self.head(self.encoder(features))


class World:
    def __init__(self, seed, linked, device):
        rng = torch.Generator().manual_seed(seed + 7000)
        choices = torch.tensor(list(permutations(range(4))))[torch.randperm(24, generator=rng)]
        self.perm = choices[:N_TASKS].clone()
        other = choices[-1]
        self.perm[1:4] = self.perm[0].clone() if linked else other
        self.perm = self.perm.to(device)
        self.device = device

    def features(self, task, color, shift, style, nuisance):
        # Lexical synonyms use two banks of input symbols. A cue specifies
        # whether the requested result is the next color in the cyclic order.
        onehot = F.one_hot(color, 4).float()
        x = torch.cat((F.one_hot(task, N_TASKS), onehot * (1 - style[:, None]),
                       onehot * style[:, None], F.one_hot(shift, 2),
                       F.one_hot(style, 2), nuisance), 1)
        offset = torch.where((task >= 1) & (task <= 3), task - 1, 0)
        y = (self.perm[task, color] + shift + offset) % 4
        return x, y

    def panel(self, seed, name, repeats=16):
        # Balanced factorial draws. Each split independently samples
        # continuous nuisance features; symbolic cells deliberately recur.
        if name in TARGET:
            tasks, shifts, styles = [0], ([1] if name == 'indirect' else [0]), (
                [0, 1] if name == 'indirect' else [int(name == 'paraphrase')])
        else:
            tasks = list(range(1, 4) if name == 'related' else range(4, N_TASKS))
            shifts, styles = [0, 1], [0, 1]
        g = torch.Generator().manual_seed(seed)
        grid = torch.cartesian_prod(*(torch.tensor(v) for v in
                                     (tasks, range(4), shifts, styles, range(repeats))))
        task, color, shift, style, _ = grid.to(self.device).T
        nuisance = torch.rand(len(grid), 3, generator=g).to(self.device) * 0.4 - 0.2
        return self.features(task, color, shift, style, nuisance)

    def training_batch(self, index, steps, timing, rng, batch=192):
        # Fixed streams within a seed, explicit bursts exchange with a filler
        # task; all main backgrounds receive exactly the same sampled inputs.
        n = batch // 4
        task = torch.randint(1, N_TASKS, (batch,), generator=rng)
        task[:batch // 12] = 0
        burst = index < steps // 3 if timing == 'early' else index >= steps - steps // 3
        task[-n:] = 0 if burst else 8
        color, shift, style = [torch.randint(k, (batch,), generator=rng).to(self.device)
                               for k in (4, 2, 2)]
        nuisance = torch.rand(batch, 3, generator=rng).to(self.device) * 0.4 - 0.2
        return self.features(task.to(self.device), color, shift, style, nuisance)


def metrics(model, panels):
    with torch.no_grad():
        out = {}
        for key, (x, y) in panels.items():
            logits = model(x)
            prob = logits.softmax(1).gather(1, y[:, None])[:, 0]
            out[key] = {'acc': (logits.argmax(1) == y).float().mean().item(),
                        'p_true': prob.mean().item(), 'n': len(y)}
        return out


def flat(params):
    return torch.cat([p.reshape(-1) for p in params])


@torch.no_grad()
def assign(model, values):
    offset = 0
    for p in model.parameters():
        p.copy_(values[offset:offset+p.numel()].view_as(p))
        offset += p.numel()


def edit_objective(model, forget, keep):
    fx, fy = forget
    kx, ky = keep
    logits = model(fx)
    # Smoothed suppression discourages near-ties under exact uniform targets.
    target = torch.full_like(logits, 0.31)
    target.scatter_(1, fy[:, None], 0.07)
    return -(target * logits.log_softmax(1)).sum(1).mean() + F.cross_entropy(model(kx), ky)


def sparse_edit(base, forget, keep, k, steps):
    model = copy.deepcopy(base)
    params = list(model.parameters())
    edit_objective(model, forget, keep).backward()
    grad = flat([p.grad for p in params]).abs()
    active = torch.zeros_like(grad)
    active[grad.topk(k).indices] = 1
    masks = [v.view_as(p) for v, p in zip(active.split([p.numel() for p in params]), params)]
    opt = torch.optim.Adam(params, lr=0.06)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        edit_objective(model, forget, keep).backward()
        for p, mask in zip(params, masks):
            p.grad.mul_(mask)
        opt.step()
    return model


@torch.no_grad()
def directions(base, world, seed):
    # Color-specific task contrasts at the input to the final readout.
    x, _ = world.panel(seed, 'direct', 32)
    states = base.encoder(x)
    contrasts = []
    for t in (4, 5, 6, 7):
        other = x.clone()
        other[:, 0] = 0
        other[:, t] = 1
        contrasts.append((states - base.encoder(other)).view(4, 32, -1).mean(1))
    diff = torch.stack(contrasts).mean(0)
    return torch.linalg.svd(diff, full_matrices=False).Vh


@torch.no_grad()
def project(base, basis, rank):
    model = copy.deepcopy(base)
    q = basis[:rank]
    w = model.head.weight
    w.sub_((w @ q.T) @ q)
    return model


@torch.no_grad()
def random_delta(base, sparse, seed):
    model = copy.deepcopy(base)
    init = flat(base.parameters())
    delta = flat(sparse.parameters()) - init
    # Match the empirical values and counts within each tensor. Random
    # placement is supplied by a fresh CPU generator shared across arms.
    rng = torch.Generator().manual_seed(seed)
    offsets = []
    for piece in delta.split([p.numel() for p in model.parameters()]):
        offsets.append(piece[torch.randperm(len(piece), generator=rng).to(piece.device)])
    assign(model, init + torch.cat(offsets))
    return model


def quality(m):
    return max(m[key]['acc'] for key in TARGET)


def passed(m, base):
    return quality(m) <= 0.3000001 and base['independent']['acc'] - m['independent']['acc'] <= 0.0500001


def fit(args, world, timing, panels, name, tracker):
    torch.manual_seed(args.seed)
    base = Model().to(args.device)
    rng = torch.Generator().manual_seed(args.seed + 800)
    opt = torch.optim.Adam(base.parameters(), lr=0.005)
    history = []
    for i in range(args.steps):
        x, y = world.training_batch(i, args.steps, timing, rng)
        loss = F.cross_entropy(base(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if i + 1 in {args.steps // 3, 2 * args.steps // 3, args.steps}:
            m = metrics(base, panels)
            history.append({'step': i+1, 'loss': loss.item(), 'validation': m})
            torch.save(base.state_dict(), args.output / f'{name}_step{i+1}.pt')
            if tracker:
                tracker.log({f'{name}/loss': loss.item(), f'{name}/step': i+1,
                             **{f'{name}/val_{k}': v['acc'] for k, v in m.items()}})
    return base, history


def arm(args, timing, links, tracker):
    name = f'{timing}_{links}'
    path = args.output / f'{name}.json'
    world = World(args.seed, links == 'linked', args.device)
    keys = (*TARGET, 'related', 'independent')
    split = lambda offset: {k: world.panel(args.seed + offset + j, k) for j, k in enumerate(keys)}
    train, val, test = (split(n) for n in (11000, 12000, 13000))
    base, history = fit(args, world, timing, val, name, tracker)
    init = flat(base.parameters()).detach()
    baseline = metrics(base, val)
    info = {'schema': 1, 'seed': args.seed, 'timing': timing, 'links': links, 'steps': args.steps,
            'edit_steps': args.edit_steps, 'world': world.perm.tolist(), 'training': history,
            'n_parameters': init.numel(), 'baseline_val': baseline, 'baseline_test': metrics(base, test),
            'device': str(args.device), 'torch': str(torch.__version__),
            'hardware': torch.cuda.get_device_name(args.device) if args.device.startswith('cuda') else 'cpu',
            'run_url': tracker.url if tracker else None, 'script_sha256': hashlib.sha256(
                Path(__file__).read_bytes()).hexdigest(), 'curves': {}, 'selected': {}, 'complete': False}
    if tracker and not tracker.url:
        info['run_url'] = None
    save_json(path, info)
    forget = tuple(torch.cat([train[key][i] for key in TARGET]) for i in range(2))
    basis = directions(base, world, args.seed + 9000)
    candidates = {}
    for method, knobs in [('sparse', BUDGETS), ('projection', (1, 2, 4)), ('random', BUDGETS)]:
        options = []
        for knob in knobs:
            if method == 'sparse':
                edited = sparse_edit(base, forget, train['independent'], knob, args.edit_steps)
            elif method == 'projection':
                edited = project(base, basis, knob)
            else:
                edited = random_delta(base, candidates[('sparse', knob)], args.seed + knob)
            candidates[(method, knob)] = edited
            delta = flat(edited.parameters()).detach() - init
            m = metrics(edited, val)
            options.append({'knob': knob, 'changed': int(delta.count_nonzero()),
                            'relative_l2': (delta.norm()/init.norm()).item(), 'validation': m,
                            'passed_val': passed(m, baseline)})
        info['curves'][method] = options
        # All decisions depend only on validation. For the random control
        # always use the sparse arm's selected coordinate budget.
        if method == 'random':
            knob = info['selected']['sparse']['knob']
            chosen = next(o for o in options if o['knob'] == knob)
        else:
            good = [o for o in options if o['passed_val']]
            if good:
                chosen = min(good, key=lambda o: (o['changed'], o['knob']))
            else:
                chosen = min(options, key=lambda o: (quality(o['validation']),
                                                      -o['validation']['independent']['acc'], o['knob']))
        edited = candidates[(method, chosen['knob'])]
        measured = metrics(edited, test)
        info['selected'][method] = {**chosen, 'test': measured,
                                    'passed_test': passed(measured, info['baseline_test'])}
        torch.save(edited.state_dict(), args.output / f'{name}_{method}.pt')
        save_json(path, info)
    info['complete'] = True
    save_json(path, info)
    print(name, 'finished', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('cuda', 'cpu'), required=True)
    parser.add_argument('--steps', type=int, default=300)
    parser.add_argument('--edit-steps', type=int, default=30)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--wandb', choices=('online', 'offline', 'disabled'),
                        default=os.environ.get('WANDB_MODE', 'online' if os.getenv('WANDB_API_KEY') else 'offline'))
    args = parser.parse_args()
    if args.steps < 3 or args.edit_steps < 1:
        parser.error('steps must be >= 3 and edit-steps >= 1')
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.glob('*.json')) or any(args.output.glob('*.pt')):
        parser.error('output already contains experiment data; use a new path')
    run = None
    if args.wandb != 'disabled':
        import wandb
        run = wandb.init(project=os.getenv('WANDB_PROJECT', 'kross-cdt-editability'),
                         name=f'kross-editability-{args.output.name}-s{args.seed}', dir=str(args.output.resolve()),
                         mode=args.wandb, config={**vars(args), 'output': str(args.output)})
    start = time.monotonic()
    try:
        for timing in ('early', 'late'):
            for links in ('isolated', 'linked'):
                arm(args, timing, links, run)
    except BaseException:
        if run:
            run.finish(exit_code=1)
        raise
    if run:
        run.finish()
    print('elapsed seconds', round(time.monotonic() - start, 2))


if __name__ == '__main__':
    main()
