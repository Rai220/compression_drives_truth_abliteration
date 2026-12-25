"""Compute the preregistered difference of differences and budget curves by world."""
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
K=[1,2,4,8,16,32]
ARMS=['linked','shuffled']
MODES=['exception','coherent']
METHODS=['selected','global','entity']


def rows(results):
    rows=[]
    for r in results:
        for arm,a in r['arms'].items():
            for mode,g in a['edits'].items():
                for method in METHODS:
                    cand=[v for v in g['candidates'] if v['editor']==(g['chosen'][str(v['k'])] if method=='selected' else method)]
                    assert [v['k'] for v in cand]==K
                    ok=[v for v in cand if v['success']]
                    first=ok[0] if ok else None
                    rows.append(dict(seed=r['seed'],arm=arm,mode=mode,method=method,
                                     rank=K.index(first['k']) if first else len(K),
                                     first_k=first['k'] if first else None,
                                     first_l0=first['l0'] if first else None, first_l2=first['l2'] if first else None,
                                     exact=[int(v['success']) for v in cand],cumulative=np.maximum.accumulate([int(v['success']) for v in cand]).tolist()))
    return rows


def interval(values):
    values=np.array(values)
    rng=np.random.default_rng(447720)
    reps=values[rng.integers(len(values),size=(20000,len(values)))].mean(1)
    return dict(mean=float(values.mean()),ci=np.quantile(reps,[.025,.975]).tolist(),individual=values.tolist())


def summarize(results):
    cases=rows(results)
    seeds=[r['seed'] for r in results]
    out={'seeds':seeds,'cases':cases,'models':{},'bits':{},'comparisons':{},'budgets':K,'rates':{},
         'epoch_count':results[0]['epochs'],'parameters':results[0]['arms']['linked']['n_params']}
    for arm in ARMS:
        out['bits'][arm]=interval([r['arms'][arm]['bits']['gain_per_property'] for r in results])
        out['models'][arm]={m:{s:sum(r['arms'][arm]['controls'][m][s]['pass_gate'] for r in results) for s in ('dev','test')}
                            for m in ['base',*MODES]}
    out['bits']['paired_difference']=interval([r['arms']['linked']['bits']['gain_per_property']-r['arms']['shuffled']['bits']['gain_per_property'] for r in results])
    for method in METHODS:
        selection={(z['seed'],z['arm'],z['mode']):z for z in cases if z['method']==method}
        contrasts={}
        for arm in ARMS:
            diff=[selection[s,arm,'exception']['rank']-selection[s,arm,'coherent']['rank'] for s in seeds]
            contrasts[arm]=interval(diff)
            for m in MODES:
                g=[selection[s,arm,m] for s in seeds]
                successes=[v for v in g if v['first_k']!=None]
                out['rates']['/'.join([method,arm,m])]=dict(exact=np.sum([z['exact'] for z in g],axis=0).tolist(),
                           cumulative=np.sum([z['cumulative'] for z in g],axis=0).tolist(),failures=[z['seed'] for z in g if z['first_k'] is None],
                           mean_actual_l0_among_success=float(np.mean([v['first_l0'] for v in successes])) if successes else None,
                           median_l2_among_success=float(np.median([v['first_l2'] for v in successes])) if successes else None)
        contrasts['interaction']=interval(np.subtract(contrasts['linked']['individual'],contrasts['shuffled']['individual']))
        out['comparisons'][method]=contrasts
    return out


if __name__=='__main__':
    directory=HERE/'raw'
    paths=sorted(directory.glob('main-*/result.json'))
    if not paths:
        paths=sorted((HERE/'measurements').glob('*.json'))
    results=[json.loads(p.read_text()) for p in paths]
    assert len(results)==12
    s=summarize(results)
    (HERE/'summary.json').write_text(json.dumps(s,indent=1)+'\n')
    print('parameters',s['parameters'],'bits',s['bits'])
    print('primary',s['comparisons']['selected'])
    print('models',s['models'],'curves',s['rates'])
