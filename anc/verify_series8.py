"""Offline verification of the article, including paired CIs and exact two-sided sign tests."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import hashlib
import json
import math

HERE=Path(__file__).resolve().parent
K=[1,2,4,8,16,32]


def load_series8_records():
    mono = HERE / 'series8-results.json'
    if mono.is_file():
        return json.loads(mono.read_text(encoding='utf-8'))
    pdir = HERE / 's8_parts'
    manifest = json.loads((pdir / 'manifest.json').read_text(encoding='utf-8'))
    def read_part(fname):
        raw = (pdir / fname).read_bytes()
        info = manifest['shards'][fname]
        assert len(raw) == info['bytes'], f'Size mismatch on {fname}'
        assert hashlib.sha256(raw).hexdigest() == info['sha256'], f'SHA-256 mismatch on {fname}'
        return json.loads(raw.decode('utf-8'))
    out = {'check': manifest['check'], 'summary': read_part('summary.json')}
    for k in ('s81', 's82', 's84', 's85', 's86', 's88', 's89', 's810'):
        out[k] = read_part(f'{k}.json')
    for k in ('s87', 's811', 's812'):
        mods = []
        for ci in range(manifest[f'{k}_chunks']):
            mods.extend(read_part(f'{k}_models_{ci}.json'))
        out[k] = {'items': read_part(f'{k}_items.json'), 'models': mods}
    return out


D=load_series8_records()
S=D['summary']
IDX=defaultdict(list)
for line in (HERE/'series8-bootstrap.txt').read_text().splitlines():
    n=len(line)
    row=[int(x,32) for x in line]
    assert max(row)<n
    IDX[n].append(row)
assert {k:len(v) for k,v in IDX.items()}=={4:20000,8:20000,24:20000,32:20000}
assert D['check']=='CDT8-1'
if not __debug__:
    raise SystemExit('Do not use python -O for verification.')


def near(x,y):
    assert math.isclose(x,y,abs_tol=1e-9,rel_tol=0), (x,y)


def verify(label,values,record):
    x=list(values)
    pos=sum(v>1e-10 for v in x)
    neg=sum(v< -1e-10 for v in x)
    n=pos+neg
    prob=min(1.,2*sum(math.comb(n,i) for i in range(min(pos,neg)+1))/(2**n))
    assert [pos,neg,len(x)]==[record['positive'],record['negative'],record['n']]
    near(mean(x),record['mean'])
    near(prob,record['sign_p'])
    samples=sorted(sum(x[i] for i in r)/len(x) for r in IDX[len(x)])
    ci=[]
    for j,t in enumerate((.025,.975)):
        z=(len(samples)-1)*t
        i=int(z)
        q=samples[i]+(z-i)*(samples[i+1]-samples[i])
        near(q,record['ci95'][j])
        ci.append(q)
    print(f'{label:29} n={len(x):2} mean={mean(x):+.6f} 95%=[{ci[0]:+.6f}, {ci[1]:+.6f}] sign_p={prob:.7g}')


def paired(group,f):
    return [mean(f(m) for m in p) for p in group]


def contrast(group,f):
    return [mean(map(f,p[:2]))-mean(map(f,p[2:])) for p in group]


def role(m):
    return ('P','Q') if m['structure']=='L' else ('Q','P')


def B(m):
    a,b=role(m)
    return m['ranks'][b]-m['ranks'][a]


def transfer(m,mask1,mask2):
    if not m['valid']:
        return 0.
    f=m['probe']['test_flips']
    v=(mean(f[i] for i in mask1)-mean(f[i] for i in mask2))/4
    return v if m['structure']=='L' else -v


def check_synthetic():
    for key,ns in [('s82',32),('s84',24),('s85',24),('s86',24),('s88',32),('s89',24),('s810',24)]:
        assert len(D[key])==ns
        for p in D[key]:
            assert [r['structure'] for r in p]==['L','X']*(2 if key in ('s85','s86','s88') else 1)
    for key in ('s82','s85','s86','s89'):
        masks={'P':[0,1,2,3],'Q':[0,1,4,5]} if key in ('s82','s89') else {'P':[0,1],'Q':[0,3 if key=='s85' else 2]}
        masks['one']=[0]
        for group in D[key]:
            for m in group:
                for typ,idx in masks.items():
                    hits=[]
                    for c in m['edits'][typ]:
                        assert 0<c['l0']<=c['k']
                        ok=all(f==4*int(j in idx) for j,f in enumerate(c['test_flips']))
                        assert ok==c['success']
                        hits.append(ok and m['valid'])
                    assert (hits+[True]).index(True)==m['ranks'][typ]
    rows=D['s82']
    s=S['main-summary']['summary']
    verify('S8-2 rank',paired(rows,B),s['B'])
    verify('S8-3 transfer',paired(rows,lambda m:transfer(m,[2,3],[4,5])),s['transfer'])
    for j,name in enumerate(['whole','mixed','one']):
        count=sum(m['ranks'][(*role(m),'one')[j]]<6 for pair in rows for m in pair)
        near(count/64,s[name+'_by_32']['mean'])
        print('  64 models',name,count)
    verify('S8-5 copy minus parity',contrast(D['s85'],B),S['parity-main-summary']['B']['contrast'])
    verify('S8-6 both unseen',paired([p[2:] for p in D['s86']],B),S['support-main-summary']['B']['limited'])


def ok(m,typ,e):
    idx={'P':[0,1,2],'Q':[0,3,4],'S':[0]}[typ]
    return e['kept']>=.98*e['prior'] and all((e['opposite'] if j in idx else e['old'])[j]>=.75*e['forms'] for j in range(7))


def check_pythia():
    count=Counter()
    for p in D['s84']:
        for m in p:
            assert m['base']['valid'] and not (m['base']['cache_mismatch_target'] or m['base']['cache_mismatch_other'])
            for typ,tag in zip([*role(m),'S'],['block','mixed','single']):
                rows=m['edits'][typ]
                assert [e['budget_k'] for e in rows]==K
                hits=[ok(m,typ,e['test']) for e in rows]
                assert hits==[e['success'] for e in rows]
                assert (hits+[True]).index(True)==m['ranks'][typ]
                dev=[ok(m,typ,e['dev']) for e in rows]
                count[tag,'first_pass']+=int(any(dev) and hits[dev.index(True)])
                for k,h in zip(K,hits):
                    count[tag,f'fixed{k}']+=int(h)
    for k,v in count.items():
        near(v/48,S['pythia-robustness']['_'.join(k)]['mean'])
    def ripple(m):
        row=m['edits']['R'][0]['test']['opposite']
        return (sum(row[1:3])-sum(row[3:5]))/24*(1 if m['structure']=='L' else -1)
    s=S['pythia-summary']['summary']
    verify('S8-4 Pythia rank',paired(D['s84'],B),s['B'])
    verify('S8-4 Pythia transfer',paired(D['s84'],ripple),s['transfer'])
    print('  Pythia fixed K',dict(count))
    def effect(m,kind):
        a,b=role(m)
        def hit(typ,key):
            row=m['edits'][typ][key]
            assert row['lr']==(.018/math.sqrt(32) if key=='scaled' else .018)
            valid=all(min(ev['old'])>=.75*ev['forms'] and ev['other_hits']>=.9*ev['other_n'] for ev in [m['test'],m['dev']])
            result=valid and ok(m,typ,row['test'])
            assert result==row['success']
            return int(result)
        if kind=='single_diff':
            return hit(a,'single')-hit(b,'single')
        return hit(a,'scaled')-hit(a,'standard')
    for k in ['single_diff','whole_gain_pass_rate']:
        verify('S8-10 '+k,paired(D['s810'],lambda m:effect(m,k)),S['step-summary'][k])


def check_recovery():
    w=D['s81']
    ss=[i['strict_selection'] for i in w['worlds'] if all(i['strict_selection'][k]['passed'] for k in ['linked','shuffled'])]
    assert len(ss)==8
    def curve(rec,st,metric):
        d=rec[st]['coherent']
        a,c=[d[k]['r16_old_acc'] for k in ('A','C')]
        near(a[0],c[0])
        delta=[x-y for x,y in zip(a,c)]
        doses=w['doses']
        if metric=='t_own50':
            return a[doses.index(d['A']['d50'])]-c[doses.index(d['C']['d50'])]
        if metric=='t_auc':
            return sum((v-u)*(x+y)/64 for u,v,x,y in zip(doses,doses[1:],delta,delta[1:]))
        return delta[doses.index(8)]
    for m in ['t_8','t_auc','t_own50']:
        x=[curve(rec,'linked',m)-curve(rec,'shuffled',m) for rec in ss]
        verify('S8-1 '+m,x,S['recovery']['results']['strict_selection']['contrast'][m])


def check_union():
    raw=D['s87']
    assert len(raw['models'])==48 and len({t['signature'] for t in raw['items']})==800
    scores={}
    for m in raw['models']:
        assert m['kv_max_error']<1e-3 and len(m['rows'])==800 and m['chains']['n']==240
        for u,c,o,p,f in m['rows']:
            near(u+c+o,1)
            near(p-u,p*o)
        scores[m['group'],m['seed'],m['mode']]=[mean(x[j] for x in m['rows']) for j in (0,3)]
    def gap(g,s,i):
        return scores[g,s,'random'][i]-scores[g,s,'coherent'][i]
    for g in ['tiny','small','medium','large','pcg64','l4']:
        for i,k in enumerate(('union_gap','pair_gap')):
            near(mean(gap(g,s,i) for s in range(42,46)),S['union-summary'][g]['all'][k]['mean'])
    u,p=[[mean(gap(g,s,i) for g in ('large','pcg64','l4')) for s in range(42,46)] for i in (0,1)]
    for k,arr in [('union_gap',u),('pair_gap',p),('omitted',[y-x for x,y in zip(u,p)])]:
        verify('S8-7 '+k,arr,S['union-summary']['86M']['all'][k])
    print('  Relative reduction',1-mean(u)/mean(p))


def check_cue():
    def rate(m,tag,near=True):
        j=1 if ((m['structure']=='L')==near) else 3
        return mean(m['changes'][tag]['flips'][j])*int(m['valid'])
    d=S['cue-main-summary']
    verify('S8-8 replication',contrast(D['s88'],lambda m:rate(m,'root')-rate(m,'root',False)),d['root_transfer']['contrast'])
    verify('S8-8 cue',paired([p[2:] for p in D['s88']],lambda m:rate(m,'cue')-rate(m,'other')),d['partner_effect']['parity'])


def check_geometry():
    def price(m):
        h=m['gram']
        g=[[x/math.sqrt(h[i][i]*h[j][j]) for j,x in enumerate(row)] for i,row in enumerate(h)]
        for name,idx in [('P',[0,1,2,3]),('Q',[0,1,4,5]),('one',[0])]:
            # Gaussian elimination on the 8x8 Gram matrix, independently of NumPy/SVD.
            a=[r+[float(i in idx)] for i,r in enumerate(g)]
            for i in range(8):
                k=max(range(i,8),key=lambda r:abs(a[r][i]))
                a[i],a[k]=a[k],a[i]
                a[i]=[v/a[i][i] for v in a[i]]
                for j in range(8):
                    if j!=i:
                        a[j]=[x-a[j][i]*y for x,y in zip(a[j],a[i])]
            c=sum(a[i][-1] for i in idx)
            assert math.isclose(c,m['pred'][name]['linear'],rel_tol=1e-6)
        diff=m['pred']['Q']['linear']-m['pred']['P']['linear']
        true=m['ranks']['Q']-m['ranks']['P']
        return .5*((diff*true>0)-(diff*true<0))
    verify('S8-9 above chance',paired(D['s89'],price),S['geometry-main-summary']['advantage'])


def check_postedit():
    d=D['s811']
    inputs={m['signature'] for m in d['items']}
    assert len(inputs)==336 and not inputs.intersection(m['signature'] for m in D['s87']['items'])
    assert len(d['models'])==12
    for dom in ('derivative_poly','arithmetic','algebra','equation'):
        for method in ('fisher','raw'):
            for j in ([0,1,2,3,4,5] if dom=='derivative_poly' else [1]):
                by_seed=defaultdict(list)
                for m in d['models']:
                    a,b=[m['results'][k]['metrics'][dom] for k in ('base',method)]
                    assert len(a)==len(b)==(192 if dom=='derivative_poly' else 48)
                    for p,u,c,o,logt,exact in a+b:
                        near(p-u,p*o)
                        near(u+c+o,1)
                        assert logt<=0 and exact in (0,1,None)
                    by_seed[m['seed']].append(mean(y[j]-x[j] for x,y in zip(a,b)))
                key=m['columns'][j]
                report=S['postedit-summary'][dom][key]['delta_'+method]
                x=[mean(by_seed[i]) for i in range(42,46)]
                near(mean(x),report['mean'])
                if dom=='derivative_poly' and j in (0,1,5):
                    verify('S8-11 '+method+' '+key,x,report)


def check_loss():
    seen=set()
    for key in ('s87','s811','s812'):
        inputs={i['signature'] for i in D[key]['items']}
        assert not seen.intersection(inputs)
        seen.update(inputs)
    assert len(seen)==1472
    for code,methods,agg in [('s811',['base','fisher','raw'],'postedit-mass'),
                             ('s812',['base','binary','full'],'loss-mass')]:
        entries=D[code]['models']
        assert len(entries)==12
        for measure in ['T','S','exact','U','P']:
            values=defaultdict(list)
            for m in entries:
                row=[]
                for method in methods:
                    obs=m['results'][method]['metrics']['derivative_poly']
                    assert len(obs)==192
                    vals=[]
                    for p,u,c,o,logt,exact in obs:
                        t=math.exp(logt)
                        near(p-u,p*o)
                        near(u+c+o,1)
                        assert t/u<=1.0001
                        vals.append({'T':t,'S':t/u,'exact':exact,'U':u,'P':p}[measure])
                    row.append(mean(vals))
                values[m['seed']].append(row)
            for idx,method in enumerate(methods):
                near(mean(row[idx] for obs in values.values() for row in obs),S[agg]['derivative_poly'][measure][method]['mean'])
            delta=[mean(r[2]-r[1] for r in values[seed]) for seed in range(42,46)]
            verify(code+' contrast '+measure,delta,S[agg]['derivative_poly'][measure]['contrast'])


if __name__=='__main__':
    check_recovery()
    check_synthetic()
    check_pythia()
    check_union()
    check_cue()
    check_geometry()
    check_postedit()
    check_loss()
    print('All twelve S8 checks passed.')
