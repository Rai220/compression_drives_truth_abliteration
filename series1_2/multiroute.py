"""Exploratory follow-up on frozen checkpoints; reuse the original optimizer and masks."""
import argparse
import json
from pathlib import Path

import torch
import wandb
from train_edit import BUDGETS, TARGET, Model, World, flat, metrics, save_json, sparse_edit


def combine(panels, keys):
    return tuple(torch.cat([panels[k][i] for k in keys]) for i in range(2))


@torch.no_grad()
def reverse_scores(model, panels):
    return {k: (model(x).argmin(1) == y).float().mean().item() for k, (x,y) in panels.items()}


def criteria(metrics_, before, forget, retain):
    failure = max(metrics_[k]['acc'] for k in forget)
    loss = max(before[k]['acc'] - metrics_[k]['acc'] for k in retain)
    return failure, loss, failure <= 0.3000001 and loss <= 0.0500001


def arm(path):
    data=json.loads(path.read_text())
    world=World(data['seed'],data['links']=='linked','cuda')
    model=Model().cuda()
    model.load_state_dict(torch.load(path.with_name(path.stem+'_step300.pt'),weights_only=True))
    orig=flat(model.parameters()).detach()
    methods={}
    keys=(*TARGET,'related','independent')
    panels=lambda offset:{k:world.panel(data['seed']+offset+i,k) for i,k in enumerate(keys)}
    # Fresh noise for follow-up. Repeated underlying symbolic cells are intentional.
    fit,val,test=(panels(j) for j in (21000,22000,23000))
    forget=(*TARGET,'related') if data['links']=='linked' else TARGET
    retain=('independent',) if data['links']=='linked' else ('independent','related')
    bval,btest=metrics(model,val),metrics(model,test)
    for method in ('sparse','projection','random'):
        model.load_state_dict(torch.load(path.with_name(path.stem+'_'+method+'.pt'),weights_only=True))
        methods[method]={'argmin':reverse_scores(model,test),'argmax':metrics(model,test)}
    model.load_state_dict(torch.load(path.with_name(path.stem+'_step300.pt'),weights_only=True))
    curves=[]
    best_model=None
    best_key=None
    for budget in BUDGETS:
        new=sparse_edit(model,combine(fit,forget),combine(fit,retain),budget,data['edit_steps'])
        measured=metrics(new,val)
        suppression,damage,ok=criteria(measured,bval,forget,retain)
        delta=flat(new.parameters()).detach()-orig
        count=int(delta.count_nonzero())
        key=(0,count,budget) if ok else (1,suppression,damage,budget)
        curves.append(dict(budget=budget,changed=count,rel_l2=float(delta.norm()/orig.norm()),metrics=measured,passed=ok))
        if best_key is None or key < best_key:
            best_key=key
            best_model,new_budget=new,budget
    m=metrics(best_model,test)
    record=next(r for r in curves if r['budget']==new_budget)
    return {'baseline':btest,'val_baseline':bval,'seed':data['seed'],'timing':data['timing'],'links':data['links'],
            'fixed_first_study_models':methods,'curves':curves,'selected':record,'test':m,
            'passed_test':criteria(m,btest,forget,retain)[2],
            'argmin':reverse_scores(best_model,test)}, best_model


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    with wandb.init(name='kross-multiroute-42-49',config={'seeds':'42–49','budgets':list(BUDGETS),
          'steps':30,'panels':'all reachable routes','study':'posthoc'},dir=str(args.output.resolve())) as run:
        for seed in range(42,50):
            files=sorted(Path(f'runs/seed{seed}').glob('*.json')); assert len(files)==4
            for path in files:
                d,model=arm(path)
                d['run_url']=run.url
                newpath=args.output/f'{seed}_{path.stem}.json'
                save_json(newpath,d)
                torch.save(model.state_dict(),newpath.with_suffix('.pt'))
                run.log({'seed':seed,'budget':d['selected']['budget'],'success':int(d['passed_test']),
                         'independent':d['test']['independent']['acc'],'related':d['test']['related']['acc']})
            print('finished',seed,flush=True)


if __name__=='__main__':
    main()
