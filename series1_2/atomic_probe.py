"""Post-hoc, single-fact constrained interventions on saved graph checkpoints."""
import argparse
import json
from pathlib import Path
from statistics import mean

import torch

from graph_probe import balanced_world, estimate_score, ridge


def run(path, device):
    ck = torch.load(path, map_location=device, weights_only=True)
    e, h = ck['embedding'].double(), ck['heads'].double()
    k = ck['degree']
    y = balanced_world(ck['seed'])[0].to(device).double()
    a, g = h[:k+1], h[7:]
    total = torch.cat([a,g])
    coeff = {'unconstrained': torch.linalg.pinv(a), 'guard_constrained':torch.linalg.pinv(total)[:,:k+1]}
    assert torch.linalg.matrix_rank(total) == len(total)
    probe = ridge(e[:64],y[:64,0])
    logits = e @ h.T
    original_other = e.clone()
    rows = []
    for index in range(128,192):
        for name, inverse in coeff.items():
            # Compute the minimum-norm change for this entity only.
            updated = (e[index] - inverse @ (a @ e[index])).float().double()
            original_other[index] = updated
            after = original_other @ h.T
            other_mask = torch.arange(len(e),device=device) != index
            assert torch.equal(after[other_mask], logits[other_mask])
            old = logits[index]
            new = after[index]
            target_res = float(new[:k+1].abs().max())
            assert target_res < 1e-5
            res = float((new[7:] - old[7:]).abs().max())
            if name == 'guard_constrained':
                assert res < 1e-5
            rows.append(dict(entity=index, method=name,l0=int((e[index]!=updated).sum()),
                             target_maxlogit=target_res, guard_maxerror=res,
                             relative_row_norm=float((e[index]-updated).norm()/e[index].norm()),
                             guard_acc=float(estimate_score(new[7:][None,:], y[index:index+1,1:]).mean()),
                             probe_acc=float(estimate_score((updated@probe).reshape(1),y[index:index+1,0])),
                             baseline_probe=float(estimate_score((e[index]@probe).reshape(1),y[index:index+1,0]))))
            original_other[index] = e[index]
    return {'seed':ck['seed'], 'degree':k, 'nparams': e.numel()+h.numel(),'rows':rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights', type=Path, default=Path('results/graph/weights'))
    p.add_argument('--output', type=Path, default=Path('results/atomic'))
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    paths=sorted(args.weights.glob('world-*-d*.pt'))
    assert len(paths)==24
    for f in paths:
        d=run(f,'cuda')
        (args.output / (f.stem+'.json')).write_text(json.dumps(d)+'\n')
    print('checked 24 models, 3072 individual edits on',torch.cuda.get_device_name(),flush=True)


if __name__ == '__main__':
    main()
