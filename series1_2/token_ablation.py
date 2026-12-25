"""Intervene on the input routes to a fact in the CDT causal transformer."""
import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import wandb

from vendor.cdt_gpt import GPT

N_KEYS = 15
N_COLORS = 4
ANSWER = 24
VOCAB = 28


def inputs(key, color, style):
    return torch.stack([15 + style, key, 19 + color, torch.full_like(key, 23)], dim=-1)


def evaluate(model, table):
    with torch.no_grad():
        grid = torch.cartesian_prod(torch.arange(N_KEYS), torch.arange(4), torch.arange(4)).to(table.device)
        key, col, style = grid.T
        logits = model(inputs(key, col, style))[:, -1]
        probs = logits.softmax(-1)
        label = table[key, col] + ANSWER
        return {
            'acc': (logits.argmax(-1) == label).float().reshape(N_KEYS, -1).mean(1).tolist(),
            'p_true': probs.gather(1, label[:, None]).reshape(N_KEYS, -1).mean(1).tolist(),
            'answers': logits.argmax(-1).reshape(N_KEYS, 4, 4).tolist(),
        }


def experiment(args, seed, degree, tracker):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(130001 + seed)
    table = torch.stack([torch.randperm(4, generator=rng) for _ in range(N_KEYS)]).to(args.device)
    for child in range(1, degree + 1):
        table[child] = (table[0] + child) % 4
    model = GPT(VOCAB, 48, 4, 2, 4).to(args.device)
    data = torch.Generator().manual_seed(seed + 17000)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    for step in range(args.steps):
        key = torch.randint(N_KEYS, (128,), generator=data).to(args.device)
        color = torch.randint(4, (128,), generator=data).to(args.device)
        style = torch.randint(4, (128,), generator=data).to(args.device)
        # One style per key/color held out; all tokens appear in training.
        reserved = (key + color) % 4
        style = torch.where(style == reserved, (style + 1) % 4, style)
        loss = F.cross_entropy(model(inputs(key,color,style))[:, -1], table[key,color] + ANSWER)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in {0, args.steps // 2, args.steps - 1}:
            tracker.log({f'k{degree}/train_loss': loss.item(), f'k{degree}/step': step + 1})
    fname = args.out / f's{seed}-k{degree}'
    torch.save(model.state_dict(), fname.with_suffix('.pt'))
    model.eval()
    original = model.tok_emb.weight.detach().clone()
    # These eight rows are independent in every condition. No evaluation labels used.
    neutral = original[7:N_KEYS].mean(0)
    variants = {'base': [], 'direct': [0], 'all_routes': list(range(degree + 1)),
                'other_rows': list(range(7, 8 + degree))}
    records = {}
    for name, rows in variants.items():
        with torch.no_grad():
            model.tok_emb.weight.copy_(original)
            if rows:
                model.tok_emb.weight[rows] = neutral
        metrics = evaluate(model, table)
        holdout = []
        for key in range(N_KEYS):
            answers = metrics['answers'][key]
            holdout.append(sum(answers[c][(key+c)%4] == ANSWER + int(table[key,c]) for c in range(4))/4)
        delta = model.tok_emb.weight.detach() - original
        records[name] = {**metrics, 'heldout_acc': holdout, 'rows': rows,
                         'l0': int(delta.count_nonzero()), 'l2': float(delta.norm())}
    result = {'cloud_gpu': torch.cuda.get_device_name(), 'seed': seed, 'degree': degree,
              'train_steps': args.steps, 'train_rows': args.steps*128, 'params': model.count_params(),
              'table': table.tolist(), 'world_code_saving_bits': degree*math.log2(24),
              'run_id': tracker.id, 'torch': str(torch.__version__), 'edits': records}
    fname.with_suffix('.json').write_text(json.dumps(result) + '\n')
    tracker.log({f'k{degree}/baseline': sum(records['base']['heldout_acc'])/N_KEYS,
                 f'k{degree}/all_routes_l0': records['all_routes']['l0']})
    print(seed, degree, 'baseline mean', sum(records['base']['heldout_acc'])/N_KEYS, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=550)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    for seed in args.seeds:
        if list(args.out.glob(f's{seed}-*')):
            raise FileExistsError(f'seed {seed} already used in {args.out}')
        with wandb.init(project=os.environ['WANDB_PROJECT'],name=f'cdt-token-{args.out.name}-{seed}',
                        config={'seed':seed, 'steps':args.steps, 'method':'token-ablation'}) as run:
            for degree in (0,2,6):
                experiment(args, seed, degree, run)


if __name__ == '__main__':
    main()
