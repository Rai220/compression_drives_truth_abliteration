"""Propertywise bits versus a sequential code that uses the first transmitted property."""
import json
from pathlib import Path
import numpy as np
from summarize import interval
HERE=Path(__file__).resolve().parent


def encode(fit,held,arm,side):
    train=np.array(fit[arm])
    test=np.array(held[arm])
    cost=float(len(test))
    for j in range(train.shape[1]):
        x=np.array(fit[side]) if j==0 else train[:,0]
        y=np.array(held[side]) if j==0 else test[:,0]
        for v in (0,1):
            labels=train[x==v,j]
            p=(labels.sum()+1)/(len(labels)+2)
            correct=test[y==v,j]
            cost-=np.log2(np.where(correct,p,1-p)).sum()
    return float(cost)


if __name__=='__main__':
    records=[]
    for f in sorted((HERE/'raw').glob('main-*/result.json')):
        r=json.loads(f.read_text())
        fit,held=[r['data'][k] for k in ('fit','code_test')]
        entry={'seed':r['seed']}
        for arm in ('linked','shuffled'):
            real=encode(fit,held,arm,'z')
            fake=encode(fit,held,arm,'sham')
            entry[arm]=dict(real=real,sham=fake,bits_per_object=(fake-real)/len(held['z']))
        records.append(entry)
    assert len(records)==12
    s={a:interval([r[a]['bits_per_object'] for r in records]) for a in ('linked','shuffled')}
    s['difference']=interval([r['linked']['bits_per_object']-r['shuffled']['bits_per_object'] for r in records])
    (HERE/'joint-code.json').write_text(json.dumps(dict(worlds=records,summary=s),indent=1)+'\n')
    print(s)
