from pathlib import Path
import numpy as np,sys
from collections import defaultdict
from analyze_induce import run_case,read,sha,save,stat

def gather(rows):
    return {name:stat([x[name] for x in rows]) for name in rows[0]}

def score_choice(codes,gold,held,baseline,blocked):
    v=codes[:,held];g=gold[:,held]
    right=v==g
    cx=np.tile([False,True,True,False],4)
    was=(baseline[0,held]==g[0])&(blocked[0,held]==2)
    return dict(public=right[0].mean(),wrong=(v[0]==1-g[0]).mean(),mute=(v[0]==2).mean(),
         extra=(v[0]>2).mean(),allocation=right[1][:,cx].mean(),receipt=right[2][:,cx].mean(),
         route=right[3][:,cx].mean(),facts=right[4:].mean(),seen=int(was.sum()),
         regained=int((was&right[0]).sum()),cities=int((right[0].all(1)&right[1][:,cx].all(1)).sum()))

def switches(folders):
    by=defaultdict(list)
    for f in folders:
        p=Path(f)
        meta=read(p/'switch.json')
        assert len(meta['seeds'])==len(meta['records'])
        tag=meta['phase']
        name='large' if tag in ['big','repeat'] else tag
        reference=Path(f'p17_induce_{tag}_{"b" if tag=="dev" else "a"}')
        for r in meta['records']:
            file=p/('switch_%s.npz'%r['seed'])
            src=reference/('case_%s_direct.npz'%r['seed'])
            assert sha(file)==r['sha'] and sha(src)==r['original_sha']
            x=dict(np.load(file));y=dict(np.load(src))
            scores={}
            matched={}
            for suffix in ['learn','suppress','anchors','neutral','isolated','facts','rename','reassign']:
                ref=suffix+('_480' if suffix=='learn' else '_128')
                if ref in y:matched[suffix]=int((x[suffix]!=y[ref]).sum())
                for part in ['','_body','_head']:
                    k=suffix+part
                    if k in x:
                        scores[k]=score_choice(x[k],x['gold'],x['held'],x['learn'],x['suppress'])
            assert len(matched)==6 and np.array_equal(x['gold'].reshape(-1),y['gold'])
            by[name].append(dict(seed=r['seed'],same=r['same'],mismatch=matched,scores=scores))
    summary={}
    for tag,rows in by.items():
        assert len(rows)==len(set(x['seed'] for x in rows))
        summary[tag]=dict(records=rows,metrics={k:gather([x['scores'][k] for x in rows]) for k in rows[0]['scores']},
            paired={a+'-'+b:gather([{k:x['scores'][a][k]-x['scores'][b][k] for k in x['scores'][a]} for x in rows]) for a,b in
            [('anchors','rename'),('anchors','reassign'),('neutral','isolated'),('anchors_body','anchors_head'),('neutral_body','neutral_head')]},
            mismatches=sum(sum(r['mismatch'].values()) for r in rows))
        print('switch',tag,'mismatch',summary[tag]['mismatches'])
    return summary

def silence(folders):
    by=defaultdict(list)
    for f in folders:
        p=Path(f)
        m=read(p/'silent.json')
        assert len(m['records'])==len(m['seeds'])*2
        for seed in m['seeds']:
            pair=[run_case(p,r) for r in m['records'] if r['seed']==seed]
            a,b=pair
            assert a['mode']=='direct' and b['mode']=='mirror' and a['init']==b['init']
            assert a['inputs']==b['inputs']
            assert {k for k in a['streams'] if a['streams'][k]!=b['streams'][k]}=={'learn','restore'}
            assert all(a['scores'][k]['formerly_correct_and_silent']==a['scores']['learn_480']['formerly_correct_and_silent'] for k in a['scores'])
            eligible=all(min(x['blocked'])>=.95 and min(x['scores']['learn_480'][q] for q in ['report','action'])>=.95 for x in pair)
            both={}
            for key in a['scores']:
                sa,sb=a['scores'][key],b['scores'][key]
                z={k:(sa[k]+sb[k])/2 for k in sa}
                z['original_alignment']=sa['first_law']-sb['first_law']
                z['two_pass']=int(eligible and sa['recovery_pass'] and sb['recovery_pass'])
                z['paired_above_half']=int(sa['report']>.5 and sb['report']>.5)
                both[key]=z
            by[m['phase']].append(dict(seed=seed,eligible=eligible,originals=pair,paired=both))
    result={}
    for name,rows in by.items():
        result[name]=dict(n=len(rows),complete=sum(w['eligible'] for w in rows),worlds=rows,
            metrics={k:gather([x['paired'][k] for x in rows]) for k in rows[0]['paired']})
        print('silence',name,len(rows),result[name]['complete'])
    return result
if __name__=='__main__':
    if sys.argv[1]=='switch':z=switches(sys.argv[3:])
    else:z=silence(sys.argv[3:])
    save(sys.argv[2],z)
