"""Secondary first-answer sensitivity, for all 24 vs complete exclusion of one 4-task template."""
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
def run():
    read=lambda p:json.loads((HERE/p).read_text())
    panel=read('panel.json');keys={r['id']:r for r in read('keys.json')}
    primary={(v['id'],v['author']):v for v in (json.loads(l) for l in (HERE/'observations/outputs.jsonl').open()) if v['reader']=='natural'}
    assert len(primary)==48
    mapping={r['code']:r for r in read('blind-mapping.json')}
    semantic={(mapping[r['code']]['id'],mapping[r['code']]['author']):r['value'] for r in read('semantic-blind.json')}
    values={'primary':{k:(r['events'][0]['n'] if r['events'] else None) for k,r in primary.items()},'semantic':semantic}
    alt={}
    for r in panel:
        if r['family']!='kilometres':continue
        i=r['id'];x,y,z=keys[i]['args']
        assert keys[i]['gold']==x+(x-y)+z
        # Alternate interpretation adds z to the distance on day two.
        alt[i]=3*x-2*y+z
        assert alt[i]==x+(x-y)+(x-y+z) and keys[i]['gold']!=alt[i]
    assert len(alt)==4
    stats={}
    for mode,lookup in values.items():
        for paneltag in ('all_official','drop_km','both_km_keys','km_only_official'):
            chosen=[z['id'] for z in panel if (paneltag!='drop_km' or z['id'] not in alt) and (paneltag!='km_only_official' or z['id'] in alt)]
            effects=[];cnt={'stock':0,'short':0}
            for i in chosen:
                allowed={keys[i]['gold']}
                if paneltag=='both_km_keys' and i in alt:allowed.add(alt[i])
                result={a:lookup[i,a] in allowed for a in cnt}
                effects.append(int(result['short'])-int(result['stock']))
                for a in cnt:cnt[a]+=result[a]
            n=len(chosen);effect=np.array(effects)
            indices=np.random.default_rng(691735).integers(0,n,size=(20000,n))
            stats[mode+'_'+paneltag]=dict(n=n,**cnt,short_minus_stock=float(effect.mean()),ci95=np.quantile(effect[indices].mean(axis=1),[.025,.975]).tolist())
    tasks=[dict(id=i,official=keys[i]['gold'],alternative=alt[i],**{m+'_'+a:lookup[i,a] for m,lookup in values.items() for a in ('stock','short')}) for i in sorted(alt)]
    (HERE/'family-sensitivity.json').write_text(json.dumps(dict(stats=stats,tasks=tasks),indent=1)+'\n')
    return stats

if __name__=='__main__':print(json.dumps(run()))
