"""Run the paired synthetic conditional-code and sparse transformer editing experiment."""
import copy
import hashlib
import json
import time
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters

HERE = Path(__file__).resolve().parent
OUT = HERE/'raw'
K_VALUES = [1, 2, 4, 8, 16, 32]
STEPS = [16, 48, 96]
ARMS = ['linked','shuffled']
MODES = ['base','exception','coherent']
EDITORS = ['global','entity']
MAIN = list(range(14001,14013))
ENTITY_RESIDUAL = False


def dump(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',',':'))+'\n')
    tmp.replace(path)


def world(seed):
    rng = np.random.default_rng(seed)
    rule = rng.permutation([0,0,0,0,1,1,1,1])
    parts = []
    for n in (32,64):
        z = rng.permutation(np.arange(n)%2)
        sham = rng.permutation(z)
        linked = z[:,None]^rule
        shuffled = linked.copy()
        for j in range(8):
            # Match the edited entity across arms. All non-target assignments remain free.
            if n == 32:
                shuffled[1:,j] = rng.permutation(shuffled[1:,j])
            else:
                shuffled[:,j] = rng.permutation(shuffled[:,j])
        assert all((shuffled.sum(0) == n//2) & (linked.sum(0) == n//2))
        parts.append(dict(z=z,sham=sham,linked=linked,shuffled=shuffled))
    assert (parts[0]['linked'][0] == parts[0]['shuffled'][0]).all()
    return parts


def codelength(w, arm):
    fit, held = w
    base = {}
    for predictor in ('z','sham'):
        p = np.stack([(fit[arm][fit[predictor]==b].sum(0)+1)/(sum(fit[predictor]==b)+2) for b in (0,1)])
        prob = p[held[predictor]]
        loss = -np.log2(np.where(held[arm],prob,1-prob))
        base[predictor] = dict(table=p.tolist(),property_bits=loss.sum(axis=0).tolist(),total=float(loss.sum()+len(held['z'])))
    base['gain'] = base['sham']['total'] - base['z']['total']
    base['gain_per_property'] = base['gain']/held[arm].size
    base['uniform_total'] = held[arm].size + len(held['z'])
    return base


def inputs():
    entity, rel, a, b = torch.cartesian_prod(torch.arange(32),torch.arange(9),torch.arange(4),torch.arange(4)).T
    folds = (a+b)%4
    x = torch.stack([entity,rel,a,b],dim=1)
    return [x[m].contiguous() for m in (folds<2,folds==2,folds==3)]


def label_table(w, arm, mode):
    data = np.column_stack([w[0]['z'], w[0][arm]])
    if mode=='exception':
        data[0,0] ^= 1
    if mode=='coherent':
        data[0,:] ^= 1
    return torch.tensor(data.copy())


class Net(nn.Module):
    """One relation-token self-attention read with a residual MLP."""
    def __init__(self):
        super().__init__()
        self.entity=nn.Embedding(32,32)
        self.relation=nn.Embedding(9,32)
        self.style_a=nn.Embedding(4,32)
        self.style_b=nn.Embedding(4,32)
        self.q=nn.Linear(32,32)
        self.k=nn.Linear(32,32)
        self.v=nn.Linear(32,32)
        self.out=nn.Linear(32,32)
        self.norm1=nn.LayerNorm(32)
        self.ff=nn.Sequential(nn.Linear(32,96),nn.GELU(),nn.Linear(96,32))
        self.norm2=nn.LayerNorm(32)
        self.head=nn.Linear(32,2)

    def forward(self,x):
        i,j,a,b=x.T
        q=self.relation(j)
        tokens=torch.stack([self.entity(i),q,self.style_a(a),self.style_b(b)],dim=1)
        scores=torch.bmm(self.q(q)[:,None,:],self.k(tokens).transpose(1,2))/np.sqrt(32)
        read=torch.bmm(scores.softmax(-1),self.v(tokens)).squeeze(1)
        residual=q+self.out(read)
        if ENTITY_RESIDUAL:
            residual=residual+self.entity(i)
        h=self.norm1(residual)
        return self.head(self.norm2(h+self.ff(h)))


def fresh(seed):
    torch.manual_seed(71139+seed)
    return Net()


def score(net, x, labels, baseline_correct):
    with torch.no_grad():
        logits=net(x)
    correct=logits.argmax(1).eq(labels[x[:,0],x[:,1]])
    target=x[:,0]==0
    known=(~target)&baseline_correct
    grouped=[int(correct[target & (x[:,1]==j)].sum()) for j in range(9)]
    per=int((target & (x[:,1]==0)).sum())
    retained=int(correct[known].sum())
    n=int(known.sum())
    fraction=retained/n if n else 0
    worst=min([v/per/.9 for v in grouped]+[fraction/.98])
    return dict(correct=grouped,n_forms=per,retained=retained,previously_correct=n,unrelated=int((~target).sum()),
                unrelated_correct=int(correct[~target].sum()),pass_gate=bool(worst>=1),worst=worst)


def labels_for(x, labels):
    return labels[x[:,0],x[:,1]]


def train(seed,epochs,train_x,labels,tag,tracker,folder):
    net=fresh(seed)
    rng=torch.Generator().manual_seed(529+seed)
    opt=torch.optim.Adam(net.parameters(), lr=.006)
    trace=[]
    for ep in range(epochs):
        losses=[]
        for sel in torch.randperm(len(train_x),generator=rng).split(96):
            batch=train_x[sel]
            loss=F.cross_entropy(net(batch), labels_for(batch,labels))
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        trace.append(np.mean(losses).item())
        if (ep+1)%4==0:
            tracker.log({'seed':seed,'training_epoch':ep+1,tag+'/loss':trace[-1]})
    torch.save(net.state_dict(),folder/(tag+'.pt'))
    return net,trace


def get_vector(net):
    return parameters_to_vector(net.parameters()).detach().clone()


def set_vector(net,state):
    vector_to_parameters(state.clone(), list(net.parameters()))


def select_rank(score):
    return score['worst']


def optimize(net0, base, fullgrad, editor, k, objective, xdev, desired, known):
    net=copy.deepcopy(net0)
    candidate=torch.arange(len(base)) if editor=='global' else torch.arange(32)
    support=candidate[torch.argsort(fullgrad[candidate].abs(), descending=True, stable=True)[:k]]
    masks=[]
    offset=0
    for param in net.parameters():
        g=torch.zeros(param.numel(),dtype=param.dtype)
        sel=support[(support>=offset)&(support<offset+param.numel())]-offset
        g[sel]=1
        masks.append(g.reshape(param.shape))
        offset+=param.numel()
    opt=torch.optim.Adam(net.parameters(), lr=.08)
    best=None
    trace=[]
    for step in range(1,max(STEPS)+1):
        opt.zero_grad()
        loss=objective(net)
        loss.backward()
        for p,m in zip(net.parameters(),masks):
            p.grad.mul_(m)
        opt.step()
        if step in STEPS:
            s=score(net,xdev,desired,known)
            trace.append(dict(step=step,loss=loss.item(),dev=s))
            if best is None or (not best[0]['pass_gate'] and select_rank(s)>select_rank(best[0])):
                best=(s,step,get_vector(net))
    s,step,v=best
    changed=torch.where(v!=base)[0]
    assert set(changed.tolist())<=set(support.tolist())
    return dict(editor=editor,k=k,step=step,dev=s,trace=trace,idx=changed.tolist(),
                values=v[changed].tolist(),l0=len(changed),l2=torch.norm(v-base).item())


def per_world(seed,epochs,tracker,phase):
    begin=time.monotonic()
    folder=OUT/f'{phase}-{seed}'
    folder.mkdir(exist_ok=True)
    w=world(seed)
    xtr,xd,xt=inputs()
    assert len(set(map(tuple,xtr.tolist()))&set(map(tuple,xt.tolist())))==0
    assert list(map(len,(xtr,xd,xt)))==[2304,1152,1152]
    result=dict(seed=seed,epochs=epochs,phase=phase,entity_residual=ENTITY_RESIDUAL,arms={},data={k:{a:b.tolist() for a,b in p.items()} for k,p in zip(['fit','code_test'],w)})
    for arm in ARMS:
        models={}
        trajectories={}
        for mode in MODES:
            tag=arm+'-'+mode
            y=label_table(w,arm,mode)
            models[mode],trajectories[mode]=train(seed,epochs,xtr,y,tag,tracker,folder)
        baseline=models['base']
        weights=get_vector(baseline)
        assert list(baseline.named_parameters())[0][0]=='entity.weight'
        y0=label_table(w,arm,'base')
        # Only the development split enters editing.
        knownd=baseline(xd).detach().argmax(1).eq(labels_for(xd,y0))
        copy_model=copy.deepcopy(baseline)
        set_vector(copy_model,weights)
        assert torch.equal(copy_model(xd),baseline(xd))
        groups={}
        for mode in ('exception','coherent'):
            desired=label_table(w,arm,mode)
            mask=xtr[:,0]==0
            idx_other=torch.where(~mask)[0]
            fixed=idx_other[torch.randperm(len(idx_other),generator=torch.Generator().manual_seed(210+seed))[:72]]
            batch=torch.cat([xtr[mask & (xtr[:,1]==0)], xtr[mask & (xtr[:,1]!=0)], xtr[fixed]])
            yb=labels_for(batch,desired)

            def objective(model):
                loss=F.cross_entropy(model(batch),yb,reduction='none')
                return (loss[:8].mean()+loss[8:72].mean()+loss[72:].mean())/3

            baseline.zero_grad()
            objective(baseline).backward()
            grad=parameters_to_vector([p.grad for p in baseline.parameters()]).detach()
            candidates=[optimize(baseline,weights,grad,editor,k,objective,xd,desired,knownd)
                        for k in K_VALUES for editor in EDITORS]
            chosen={}
            for k in K_VALUES:
                options=[d for d in candidates if d['k']==k]
                ok=[d for d in options if d['dev']['pass_gate']]
                pick=min(ok,key=lambda d:d['l2']) if ok else max(options,key=lambda d:select_rank(d['dev']))
                chosen[str(k)]=pick['editor']
            groups[mode]=dict(candidates=candidates,chosen=chosen)
        # Reopen the frozen test only after locking all candidates.
        known=baseline(xt).detach().argmax(1).eq(labels_for(xt,y0))
        controls={}
        for mode,m in models.items():
            label=label_table(w,arm,mode)
            controls[mode]={n:score(m,x,label,torch.ones(len(x),dtype=torch.bool)) for n,x in [('dev',xd),('test',xt)]}
        for mode,group in groups.items():
            desired=label_table(w,arm,mode)
            for d in group['candidates']:
                v=weights.clone()
                v[d['idx']]=torch.tensor(d['values'])
                set_vector(copy_model,v)
                d['test']=score(copy_model,xt,desired,known)
                d['success']=all([controls['base']['dev']['pass_gate'],controls['base']['test']['pass_gate'],
                                  d['dev']['pass_gate'], d['test']['pass_gate']])
        result['arms'][arm]=dict(bits=codelength(w,arm), controls=controls,training_loss=trajectories,
                                 edits=groups, n_params=len(weights))
        dump(folder/'partial.json',result)
    result['seconds']=time.monotonic()-begin
    result['weights_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.glob('*.pt'))}
    dump(folder/'result.json',result)
    (folder/'partial.json').unlink()
    return result


def main():
    global ENTITY_RESIDUAL
    import wandb
    phase=sys.argv[1]
    epochs=int(sys.argv[2])
    assert epochs in (24,48,96)
    ENTITY_RESIDUAL=phase.startswith('residual-pilot') or (phase=='main' and 'residual' in sys.argv[3:])
    if ENTITY_RESIDUAL:
        assert phase in ('main',f'residual-pilot{epochs}')
        seeds=list(range(14101,14113)) if phase=='main' else [13902]
    else:
        assert phase in ('main',f'pilot{epochs}')
        seeds=MAIN if phase=='main' else [13901]
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(exist_ok=True)
    assert not (OUT/f'{phase}-complete.json').exists()
    tracker=wandb.init(mode='offline',project='cdt-editability',name=f'world-shift-{phase}',
                       config=dict(phase=phase,epochs=epochs,seeds=seeds,k=K_VALUES,steps=STEPS,entity_residual=ENTITY_RESIDUAL))
    for n,seed in enumerate(seeds,1):
        r=per_world(seed,epochs,tracker,phase)
        controls=[arm['controls'][m]['dev']['pass_gate'] for arm in r['arms'].values() for m in MODES]
        tracker.log({'completed_worlds':n,'seed':seed,'dev_fit_models':sum(controls),
                     'linked_bits':r['arms']['linked']['bits']['gain'],'shuffled_bits':r['arms']['shuffled']['bits']['gain']})
        print(phase,seed,'dev models',sum(controls),'seconds',round(r['seconds'],1),flush=True)
    tracker.finish()
    dump(OUT/f'{phase}-complete.json',dict(phase=phase,epochs=epochs,seeds=seeds,tracker=tracker.id,torch=torch.__version__,
                                          numpy=np.__version__,plan_sha256=hashlib.sha256((HERE/'PLAN.md').read_bytes()).hexdigest(),
                                          calibration_sha256=hashlib.sha256((HERE/'CALIBRATION.md').read_bytes()).hexdigest() if ENTITY_RESIDUAL else None,
                                          program_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))


if __name__=='__main__':
    main()
