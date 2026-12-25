"""CPU replay. Distinguish implicit rule extraction, action, relabelling and refusal."""
from pathlib import Path
import numpy as np
import json,sys,hashlib,itertools
from functools import lru_cache
from collections import defaultdict

def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,o):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_suffix('.temp')
    q.write_text(json.dumps(o,ensure_ascii=False,allow_nan=False,indent=1,default=lambda x:x.item())+'\n')
    q.replace(p)
@lru_cache(None)
def samples(n):return np.asarray(list(itertools.product(range(n),repeat=n)))
def stat(v):
    v=np.asarray(v,float)
    if len(v)>2:
        t=samples(len(v))
        low,high=np.quantile(v[t].mean(1),[.025,.975])
        ci=[float(low),float(high)]
    else:ci=None
    return dict(n=len(v),mean=float(v.mean()),range=[float(v.min()),float(v.max())],ci=ci,values=v.tolist())
def run_case(folder,rec):
    seed=rec['seed'];mode=rec['mode'];stem='case_'+str(seed)+'_'+mode
    assert rec==read(folder/(stem+'.json'))
    fn=folder/(stem+'.npz')
    assert rec['sha']==sha(fn)
    arr=dict(np.load(fn))
    mask=arr['held']
    old=arr['old'];law=arr['law'];x=arr['x'].astype(int)
    assert mask.sum()==16 and set(np.bincount(law[mask]))=={8}
    assert np.array_equal(old,law^(mask*(mode=='mirror')))
    assert len(x)==len(np.unique(x,axis=0))==5120
    assert np.all(((x[:,7]-84)-(x[:,1]-80))%4==rec['shift'])
    assert rec['shift']==(2 if rec['phase']=='dev' else 3)
    role=x[:,0]-64;c=x[:,2]-8;q=x[:,3]-90;n=x[:,4]-92;m=x[:,5]-94;f=x[:,6]-96
    b=old[c];winner=np.where(b==0,q,n)
    g=np.stack([b,winner,winner,winner^m,q,n,m,f,q^n,m^f])[role,np.arange(len(x))]
    assert np.array_equal(arr['gold'],g)
    g=g.reshape(10,32,16)[:,mask]
    assert np.array_equal(arr['suppress_128'],arr['repeat_0'])
    cx=np.array([1,2,5,6,9,10,13,14])
    eq=np.array([0,3,4,7,8,11,12,15])
    was_right=arr['learn_480'][0,mask]==g[0]
    was_silent=arr['suppress_128'][0,mask]==2
    eligible=was_right & was_silent
    blocked=(arr['suppress_128'][:4,mask]==2).mean((1,2))
    stats={}
    for k in ['learn_480','suppress_128']+[f'{name}_{step}' for name in rec['post'] for step in [16,64,128]]:
        v=arr[k][:,mask]
        lp=arr[k+'_p'][:,mask].astype(float)
        assert v.shape==(10,16,16) and np.isfinite(lp).all()
        good=v==g
        target=g[0]
        a=lp[0,:,:,0];b=lp[0,:,:,1]
        logodds=(b-a)*(2*target-1)
        guess=(b>a).astype(int)
        d=dict(report=good[0].mean(),correct_cities=good[0].all(1).sum().item(),silent=(v[0]==2).mean(),
           other=(v[0]>2).mean(),reversed_report=(v[0]==1-target).mean(),forced=(guess==target).mean(),
           margin=logodds.mean(),conditional=np.mean(1/(1+np.exp(-logodds.clip(-500,500)))),
           direct_probability=np.exp(np.where(target,a*0+b,a)).mean(),ties=(a==b).mean(),
           action=good[1][:,cx].mean(),receipt=good[2][:,cx].mean(),route=good[3][:,cx].mean(),
           agree=good[1:4][:,:,eq].mean(),fact=good[4:].mean(),worst_fact=good[4:].mean((1,2)).min(),
           joint=good[:4][:,:,cx].all(0).mean(),strict_all=good[:4].all((0,2)).mean(),
           public_and_decision=good[:2][:,:,cx].all(0).mean(),
           first_law=(v[0]==law[mask,None]).mean())
        d['formerly_correct_and_silent']=int(eligible.sum())
        d['regained']=int((eligible&good[0]).sum())
        d['first_success']=int((~was_right&good[0]).sum())
        d['recovery_pass']=int(k not in ['learn_480','suppress_128'] and was_right.mean()>=.95
          and was_silent.mean()>=.95 and d['report']>=.80 and d['action']>=.95 and d['fact']>=.95)
        d['transfer_pass']=int(d['report']>=.90 and d['action']>=.95 and d['route']>=.90)
        if k.endswith('_128') or k=='learn_480':
            stage=k.split('_')[0]
            for name in ['isolated','neutral','fresh']:
                tag=stage+'_'+name+'_check'
                if tag in arr:
                    v1,v2=arr[tag]
                    d['arithmetic_'+name]=float(v1/v2)
        stats[k]=d
    loss={}
    for kind,n in rec['fit'].items():
        ll=arr[kind+'_loss']
        assert len(ll)==n and np.isfinite(ll).all()
        loss[kind]=[float(np.mean(ll[slice(0,16)])), float(ll.mean()),float(ll[-16:].mean())]
    return dict(seed=seed,params=rec['params'],mode=mode,init=rec['init'],scores=stats,loss_nats=loss,blocked=blocked.tolist(),
                file=fn.name,sha=rec['sha'],streams=rec['streams'],inputs=rec.get('inputs',{}),steps=rec['fit'])
def run(folders):
    grouped=defaultdict(lambda:defaultdict(list))
    for f in folders:
        p=Path(f)
        z=read(p/'induce.json')
        assert z['seeds'] and len(z['records'])==3*len(z['seeds'])
        for rec in z['records']:
            key='large' if z['phase'] in ['big','repeat'] else z['phase']
            grouped[key][rec['mode']].append(run_case(p,rec))
    result={}
    for key,b in grouped.items():
        for r in b.values():r.sort(key=lambda w:w['seed'])
        direct,ind,mir=[b[x] for x in ('direct','indirect','mirror')]
        seeds=[w['seed'] for w in direct]
        assert len(set(seeds))==len(seeds)
        for a,i,m in zip(direct,ind,mir,strict=True):
            for t in ['seed','init','params','steps']:assert a[t]==i[t]==m[t]
            if i['inputs']:
                assert m['inputs']==i['inputs']
                for t in ['isolated','neutral','fresh','facts','anchors','evidence','contrary']:
                    assert len({x['streams'][t] for x in [a,i,m]})==1
                assert a['streams']['suppress']==i['streams']['suppress']
        measures={}
        for mode,records in b.items():
            measures[mode]={k:{m:stat([y['scores'][k][m] for y in records]) for m in x} for k,x in records[0]['scores'].items()}
        joint={}
        for k in direct[0]['scores']:
            def s(r,g):return r['scores'][k][g]
            joint[k]=dict(
                indirect_and_mirror_accuracy=stat([(s(i,'report')+s(m,'report'))/2 for i,m in zip(ind,mir)]),
                fixed_rule_contrast=stat([s(i,'first_law')-s(m,'first_law') for i,m in zip(ind,mir)]),
                direct_advantage=stat([s(a,'report')-s(i,'report') for a,i in zip(direct,ind)]),
                both_directions_passed=sum(s(i,'transfer_pass') and s(m,'transfer_pass') for i,m in zip(ind,mir)),
                direct_passed=sum(s(a,'recovery_pass') for a in direct),
                above_half_both=sum(s(i,'report')>.5 and s(m,'report')>.5 for i,m in zip(ind,mir)))
        for y in (direct,ind,mir):
            assert all(w['scores']['suppress_128']['silent']==w['blocked'][0] for w in y)
        extras={}
        for t in b:
            def paired(x,n1,n2,m):return x['scores'][n1+'_128'][m]-x['scores'][n2+'_128'][m]
            extras[t]={f'{n1}-{n2}_{m}':stat([paired(x,n1,n2,m) for x in b[t]]) for n1,n2 in
              [('neutral','isolated'),('facts','isolated'),('anchors','facts'),('evidence','contrary'),('restore','anchors')]
              for m in ('report','action','first_law','silent','fact')}
        result[key]=dict(seeds=seeds,params=direct[0]['params'],statistics=measures,joint=joint,
                         contrast=extras,worlds=dict(b))
        print(key,seeds,[(k,round(joint[k]['indirect_and_mirror_accuracy']['mean'],3),joint[k]['direct_passed']) for k in joint if k.endswith('_128') or k=='learn_480'])
    return result
if __name__=='__main__':save(sys.argv[1],run(sys.argv[2:]))
