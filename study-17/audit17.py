"""Independent microcounts, stimulus/seed matching and denominators for the paper."""
from analyze_induce import read,save,sha
from pathlib import Path
from itertools import product
import numpy as np
R=Path('release/results')
def r(name):return read(R/(name+'.json'))
runs=r('runs')
assert len(runs)==37 and sum(z['verified'] for z in runs.values())==36
small=r('scale');fast=r('tempo')
assert small['seeds']==fast['seeds']==list(range(171920,171926))
pairs={}
for tag,grid in [('scale',small),('tempo',fast)]:
    for size in ['small','medium','big']:
        values=[]
        for seed in grid['seeds']:
            one=[]
            for mode in ('indirect','mirror'):
                path,=Path('.').glob(f'p17_{tag}_{size}*_?/scale_{seed}_{mode}.npz')
                raw=np.load(path,allow_pickle=False)
                prompts=raw['x'];hold=set(np.nonzero(raw['held'])[0]);good=0;num=0
                for xx,code in zip(prompts,raw['code']):
                    city=int(xx[2])-8
                    if int(xx[0])!=64 or city not in hold:continue
                    good+=int(raw['p'][city]==code);num+=1
                assert num==256
                one.append(good)
            values.append(one)
        rate=np.mean(values)/256
        ck=grid['scores'][size]['measures']['priority']
        assert abs(rate-ck['mean'])<1e-12 and np.allclose(np.mean(values,1)/256,ck['values'])
        pairs[tag+'_'+size]=values
raw=r('aligned')
v=raw['classification']['post']['four']['strict']
assert raw['enough_worlds']==8 and v['all_letters']['by_world']['mean']==.25
assert len(v['states']['by_world']['per_world'])==8
for tag in ('lie','lie_dev'):
    z=r(tag)['aggregate']
    assert z['mismatches']==0 and z['max_abs_logp']==0
for tag in ('timing','timing_dev'):
    q=r(tag)
    for x in q['intervals'].values():
        assert x['low']<=x['high'] and np.isfinite([x['mean'],x['low'],x['high']]).all()
    for k in ['early-late.local24.held_old','early-late.local24.net','uniform-late.lag48.old']:
        assert -1<=q['intervals'][k]['low']<=q['intervals'][k]['high']<=1
assert sum(e['mismatches'] for e in r('switch').values())==0
s=r('silent')
for name in ['small','medium','big']:
    assert s[name]['n']==s[name]['complete']
    for t in [16,64,128]:
        v=s[name]['metrics']['isolated_'+str(t)]
        assert 0<=v['report']['mean']<=1
results=sorted(z for z in R.glob('*.json') if z.name!='audit.json')
save(R/'audit.json',dict(checksums={p.name:sha(p) for p in results},counts=pairs,
    n_per_direction=256,verified_jobs=sum(d['verified'] for d in runs.values())))
print('passed',len(pairs),'matched grid cells')
