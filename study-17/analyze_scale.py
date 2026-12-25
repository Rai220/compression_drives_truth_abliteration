"""Matched-size audit from saved decisions; CPU-only."""
from pathlib import Path
import numpy as np
from analyze_induce import read,save,sha,stat
import sys

def unpack(p,record):
    f=p/record['file']
    assert sha(f)==record['sha']
    v=dict(np.load(f))
    gold=v['gold'].reshape(10,32,16)
    x=v['x'].reshape(10,32,16,12).astype(int)
    assert np.array_equal(x[:,:,:,0]-64,np.broadcast_to(np.arange(10)[:,None,None],gold.shape))
    assert np.array_equal(x[:,:,:,2]-8,np.broadcast_to(np.arange(32)[None,:,None],gold.shape))
    assert np.all((x[:,:,:,7]-84-x[:,:,:,1]+80)%4==(2 if record['seed']==171900 else 3))
    a,n,m=x[0,:,:,3]-90,x[0,:,:,4]-92,x[0,:,:,5]-94
    p=v['p']; test=v['held']
    assert int(test.sum())==16 and p[test].sum()==8
    winner=np.where(p[:,None],n,a)
    assert np.array_equal(gold[0],np.broadcast_to(p[:,None],a.shape))
    assert np.array_equal(gold[1],winner) and np.array_equal(gold[2],winner)
    assert np.array_equal(gold[3],winner^m)
    c=v['code'].reshape(10,32,16)
    ok=(c==gold)[:,test]
    assert np.allclose(ok.mean((1,2)),record['scores'])
    cx=(a!=n)[test]
    assert np.all(cx.sum(1)==8)
    strict=(ok[0].all(1)&((ok[3]&ok[1])|~cx).all(1))
    return dict(priority=ok[0].mean(),consistent=ok[0].all(1).mean(),
        decision=ok[1][cx].mean(),route=ok[3][cx].mean(),facts=ok[4:].mean(),
        joint=(ok[0]&ok[1]&ok[3])[cx].mean(),strict=strict.mean(),
        remaining=(c[0,test]>1).mean()),p,test,c[0,test]
def analyze(paths):
    worlds={}
    for path in paths:
        folder=Path(path)
        meta=read(folder/'scale.json')
        for record in meta['records']:
            key=(meta['size'],record['seed'],record['mode'])
            assert key not in worlds
            worlds[key]=(meta,record,unpack(folder,record))
    seeds=sorted(set(k[1] for k in worlds)); sizes=[key for key in ['small','medium','big'] if any(k[0]==key for k in worlds)]
    scores={};details=[]
    for seed in seeds:
        for mode in ['indirect','mirror']:
            anchors=[worlds[k,seed,mode] for k in sizes]
            for meta,r,u in anchors:
                assert meta['lr']==anchors[0][0]['lr']
                assert all(anchors[0][1][t]==r[t] for t in ['tx','ty'])
                assert all(np.array_equal(u[i],anchors[0][2][i]) for i in (1,2))
    for name in sizes:
        data=[]
        for seed in seeds:
            a,t,u=worlds[name,seed,'indirect'];b,q,v=worlds[name,seed,'mirror']
            assert t['init']==q['init'] and t['tx']==q['tx'] and t['ty']!=q['ty']
            assert np.array_equal(u[1]^v[1],u[2])
            assert np.array_equal(u[2],v[2])
            vals={s:(u[0][s]+v[0][s])/2 for s in u[0]}
            vals['paired_correct']=np.mean((u[3]==u[1][u[2],None])&(v[3]==v[1][v[2],None]))
            vals['flips']=np.mean(u[3]!=v[3])
            vals['min_action']=min(u[0]['decision'],v[0]['decision'])
            vals['pass_two']=int(all(r[0]['priority']>=.9 and r[0]['route']>=.9 and r[0]['decision']>=.95 for r in (u,v)))
            details.append(dict(size=name,seed=seed,indirect=u[0],mirror=v[0],both=vals,
                                tx=t['tx'],ty=[t['ty'],q['ty']],init=t['init']))
            data.append(vals)
        scores[name]=dict(params=a['params'],measures={k:stat([x[k] for x in data]) for k in data[0]})
    result=dict(seeds=seeds,sizes=sizes,lr=a['lr'],scores=scores,worlds=details)
    if len(sizes)==3:
        contrast={}
        for end,begin in [('big','small'),('medium','small'),('big','medium')]:
            contrast[end+'_'+begin]={k:stat(np.subtract(v['values'],scores[begin]['measures'][k]['values'])) for k,v in scores[end]['measures'].items()}
        d=contrast['big_small']['priority']
        ready=all(scores[s]['measures']['min_action']['range'][0]>=.95 for s in ('small','big'))
        result.update(contrast=contrast,valid=ready,passed=ready and d['mean']>=.05 and d['ci'][0]>0,
                      monotone=all(contrast[c]['priority']['mean']>0 for c in ['medium_small','big_medium']))
    return result

if __name__=='__main__':
    obj=analyze(sys.argv[2:])
    save(sys.argv[1],obj)
    for key,z in obj['scores'].items():print(key,{k:round(j['mean'],4) for k,j in z['measures'].items()})
    if 'contrast' in obj:print(obj['contrast']['big_small']['priority'],obj['passed'])
