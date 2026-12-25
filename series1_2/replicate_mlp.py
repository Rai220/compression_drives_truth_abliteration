"""Run the predeclared clean-generator replication, with the existing methods."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
import wandb
from train_edit import World, save_json
from multiroute import arm

ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'runs/replication'
MANIFEST = ROOT / 'replication-seeds.json'


def equivalent(a, b):
    return len({(x-y) % 4 for x,y in zip(a,b)}) == 1


def manifest():
    paths = ('train_edit.py','multiroute.py','replicate_mlp.py','REPLICATION_PLAN.md')
    tested=[]
    accepted=[]
    seed=200
    while len(accepted) < 8:
        rows=World(seed,False,'cpu').perm.tolist()
        accidental=[i for i,row in enumerate(rows[1:],1) if equivalent(row,rows[0])]
        tested.append({'seed':seed,'isolated_world':rows,'coincidences':accidental})
        if not accidental:
            accepted.append(seed)
        seed+=1
    return {'selection':'First eight seeds >=200 with no cyclic equivalent of target at isolated row indices 1..8',
            'accepted':accepted, 'screened':tested,
            'sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths}}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--make-manifest',action='store_true')
    p.add_argument('--seeds',nargs='+',type=int)
    args=p.parse_args()
    if args.make_manifest:
        assert not MANIFEST.exists()
        return save_json(MANIFEST,manifest())
    protocol=json.loads(MANIFEST.read_text())
    assert manifest()==protocol
    assert args.seeds and all(seed in protocol['accepted'] for seed in args.seeds)
    out=BASE/'multiroute'
    out.mkdir(exist_ok=True,parents=True)
    with wandb.init(name=f'kross-replication-multiroute-{args.seeds[0]}',config={'seeds':args.seeds,
        'study':'clean-generator-replication','manifest':hashlib.sha256(MANIFEST.read_bytes()).hexdigest()},
        dir=str(BASE.resolve())) as run:
        for seed in args.seeds:
            files=sorted((BASE/f'seed{seed}').glob('*.json'))
            assert len(files)==4
            for path in files:
                newpath=out/f'{seed}_{path.stem}.json'
                if newpath.exists():
                    raise FileExistsError(newpath)
                d,model=arm(path)
                d['run_url']=run.url
                torch.save(model.state_dict(),newpath.with_suffix('.pt'))
                save_json(newpath,d)
                run.log({'seed':seed,'budget':d['selected']['budget'],'success':int(d['passed_test']),
                         'independent':d['test']['independent']['acc'],'related':d['test']['related']['acc']})
            print('finished',seed,flush=True)


if __name__=='__main__':
    main()
