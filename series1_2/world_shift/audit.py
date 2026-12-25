"""Verify primary counts and true sparse changes by reloading all saved tensors."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters
import experiment
from experiment import ARMS, EDITORS, K_VALUES, MODES, Net, inputs

HERE=Path(__file__).resolve().parent


def recompute(net,x,y,reference):
    with torch.no_grad():
        predicted=net(x).argmax(1)
    true=y[x[:,0],x[:,1]]
    right=predicted.eq(true)
    other=x[:,0]!=0
    n=int((x[:,0].eq(0)&x[:,1].eq(0)).sum())
    target=[int(right[(x[:,0]==0)&(x[:,1]==j)].sum()) for j in range(9)]
    denom=int((other&reference).sum())
    kept=int((right&other&reference).sum())
    return dict(correct=target,n_forms=n,retained=kept,previously_correct=denom,unrelated=int(other.sum()),
                unrelated_correct=int((right&other).sum()),pass_gate=all(v>=.9*n for v in target) and denom>0 and kept>=.98*denom)


def compare(record,new):
    assert all(new[k]==record[k] for k in new),(record,new)


def audit(path):
    r=json.loads(path.read_text())
    experiment.ENTITY_RESIDUAL=r.get('entity_residual',False)
    for k,sha in r['weights_sha256'].items():
        assert hashlib.sha256((path.parent/k).read_bytes()).hexdigest()==sha
    xtr,xd,xt=inputs()
    original=r['data']['fit']
    # The two training arms and all six models see the same inputs, frequencies and labels on target.
    assert original['linked'][0]==original['shuffled'][0]
    assert np.array_equal(np.array(original['linked']).sum(0),np.array(original['shuffled']).sum(0))
    assert len({tuple(row) for x in [xtr,xd,xt] for row in x.tolist()})==4608
    count=0
    for arm in ARMS:
        a=r['arms'][arm]
        # Compute code length anew with separate loops over columns and bit values.
        lengths={}
        for key in ('z','sham'):
            fit=r['data']['fit']
            held=r['data']['code_test']
            length=len(held[key])
            for j in range(8):
                for bit in (0,1):
                    vals=[ys[j] for z,ys in zip(fit[key],fit[arm]) if z==bit]
                    p=(1+sum(vals))/(len(vals)+2)
                    for z,ys in zip(held[key],held[arm]):
                        if z==bit:
                            length-=np.log2(p if ys[j] else 1-p)
            lengths[key]=length
            assert abs(length-a['bits'][key]['total'])<1e-8
        assert abs(lengths['sham']-lengths['z']-a['bits']['gain'])<1e-8
        net=Net().eval()
        y=torch.from_numpy(np.column_stack([original['z'],original[arm]]))
        for mode in MODES:
            label=y.clone()
            if mode=='exception':
                label[0,0]^=1
            if mode=='coherent':
                label[0]^=1
            net.load_state_dict(torch.load(path.parent/f'{arm}-{mode}.pt',map_location='cpu',weights_only=True))
            for split,x in [('dev',xd),('test',xt)]:
                compare(a['controls'][mode][split],recompute(net,x,label,torch.ones(len(x),dtype=torch.bool)))
        net.load_state_dict(torch.load(path.parent/f'{arm}-base.pt',map_location='cpu',weights_only=True))
        base=parameters_to_vector(net.parameters()).detach().clone()
        known={}
        with torch.no_grad():
            for split,x in [('dev',xd),('test',xt)]:
                known[split]=net(x).argmax(1)==y[x[:,0],x[:,1]]
        for mode,group in a['edits'].items():
            label=y.clone()
            label[0,0 if mode=='exception' else slice(None)]^=1
            for v in group['candidates']:
                count+=1
                idx=torch.tensor(v['idx'],dtype=torch.long)
                assert len(set(idx.tolist()))==v['l0']<=v['k']
                if v['editor']=='entity':
                    assert all(0<=j<32 for j in idx.tolist())
                state=base.clone()
                state[idx]=torch.tensor(v['values'])
                assert int((base!=state).sum())==v['l0']
                assert abs(torch.norm(state-base).item()-v['l2'])<1e-5
                vector_to_parameters(state.clone(),net.parameters())
                for split,x in [('dev',xd),('test',xt)]:
                    compare(v[split],recompute(net,x,label,known[split]))
                valid=[z for z in v['trace'] if z['dev']['pass_gate']]
                picked=valid[0] if valid else max(v['trace'],key=lambda z:z['dev']['worst'])
                assert picked['step']==v['step']
                assert v['success']==all(v[s]['pass_gate'] and a['controls']['base'][s]['pass_gate'] for s in ('dev','test'))
            for k in K_VALUES:
                vs=[v for v in group['candidates'] if v['k']==k]
                passes=[v for v in vs if v['dev']['pass_gate']]
                chosen=min(passes,key=lambda v:v['l2']) if passes else max(vs,key=lambda v:v['dev']['worst'])
                assert group['chosen'][str(k)]==chosen['editor']
    return count


if __name__=='__main__':
    torch.set_num_threads(1)
    records={}
    for path in sorted((HERE/'raw').glob('*-*/result.json')):
        records[path.parent.name]=audit(path)
    if sys.argv[1:] and sys.argv[1]=='complete':
        assert len([n for n in records if n.startswith('main-')])==12
    out=dict(candidates=records,total_candidates=sum(records.values()),six_models_per_world=6,torch=torch.__version__)
    (HERE/'audit.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out))
