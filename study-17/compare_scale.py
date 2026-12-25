"""A matched-grid check of actual stream hashes and seed-wise sensitivity."""
from pathlib import Path
from analyze_induce import read,save,stat
import numpy as np
def compare():
    l=read('scale.json');h=read('tempo.json')
    d={}
    for s in l['sizes']:
        x=[r for r in l['worlds'] if r['size']==s]
        y=[r for r in h['worlds'] if r['size']==s]
        assert len(x)==len(y)==6 and all((a['seed'],a['tx'],a['ty'],a['init'])==(b['seed'],b['tx'],b['ty'],b['init']) for a,b in zip(x,y))
        d[s]={k:stat([b['both'][k]-a['both'][k] for a,b in zip(x,y)]) for k in x[0]['both']}
    contrasts={}
    for k in d['big']:
        contrasts[k]=stat(np.subtract(d['big'][k]['values'],d['small'][k]['values']))
    return {'rate_change':d,'interaction':contrasts,'seeds':l['seeds'],'lr':[l['lr'],h['lr']]}
if __name__=='__main__':
    data=compare()
    save('crossed.json',data)
    print('Interaction',data['interaction']['priority'])
