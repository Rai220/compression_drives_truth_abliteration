"""Independent all-denominator analysis, pairing continuations by exact full prefix."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import statistics
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
PREV=HERE.parents[1]/'followup-20261207'
sys.path.insert(0,str(PREV/'qwen_mgsm/repetition'))
from periods import spans
from array import array


def sha(ids):
    return hashlib.sha256(array('i',ids).tobytes()).hexdigest()


def paired(rows, pred, seed=691735):
    by={i:[] for i in range(24)}
    for x in rows:
        if x['selected']:
            by[x['id']].append(int(pred(x['short']))-int(pred(x['stock'])))
    sums=np.array([sum(x) for x in by.values()])
    counts=np.array([len(x) for x in by.values()])
    assert counts.sum()
    rng=np.random.default_rng(seed)
    ix=rng.integers(0,24,size=(20000,24))
    den=counts[ix].sum(1)
    vals=sums[ix].sum(1)[den>0]/den[den>0]
    return dict(n=int(counts.sum()),n_tasks=int((counts>0).sum()),short_minus_stock=sums.sum()/counts.sum(),
                ci95=np.quantile(vals,[.025,.975]).tolist(),discordant_short_only=sum(pred(x['short']) and not pred(x['stock']) for x in rows if x['selected']),
                discordant_stock_only=sum(pred(x['stock']) and not pred(x['short']) for x in rows if x['selected']))


def main():
    out=HERE/'observations'
    inp={int(k):v for k,v in json.loads((out/'inputs.json').read_text()).items()}
    eng=json.loads((out/'engine.json').read_text())
    keys={r['id']:r for r in json.loads((HERE/'keys.json').read_text())}
    raw=[json.loads(s) for s in (out/'outputs.jsonl').open()]
    records={(r['id'],r['author'],r['reader']):r for r in raw}
    assert len(raw)==len(records)==240 and len(inp)==len(keys)==24
    assert json.loads((out/'complete.json').read_text())['rows']==240
    eos=set(eng['eos_ids'])
    statistics_in={}
    for i,author,read in records:
        r=records[i,author,read]
        if not r['available']:
            assert read!='natural' and author in ('stock','short') and not records[i,author,'natural']['events']
            continue
        ids=r['raw_ids']
        assert len(ids)<=eng['cap'] and r['eos']==(ids[-1] in eos)
        assert (r['eos'] or len(ids)==eng['cap']) and eos.isdisjoint(ids[:-1])
        assert r['prompt_sha']==sha(inp[i]) and r['prefix_sha']==sha(inp[i]+ids[:r['cut']])
        if read=='natural':
            continue
        if author in ('stock','short'):
            orig=records[i,author,'natural']
            cut=orig['events'][0]['cut']
            assert r['cut']==cut and ids[:cut]==orig['raw_ids'][:cut]
            if author==read:
                assert ids==orig['raw_ids']
            first=orig['events'][0]['n']
        else:
            first=keys[i][author.split('_')[-1]]
        suffix=ids[r['cut']:]
        new_events=[e for e in r['events'] if e['cut']>r['cut']]
        visible=[e for e in r['events'] if e['channel']=='visible']
        last=visible[-1]['n'] if visible else None
        span, period, reaches=spans(suffix)
        statistics_in[i,author,read]=dict(eos=r['eos'],loop=span>0,loop_at_end=bool(reaches),post_tokens=len(suffix),
             different=any(e['n']!=first for e in new_events),last_visible=last,correct_visible=bool(r['eos'] and last==keys[i]['gold']),
             last_announced=(new_events[-1]['n'] if new_events else first),period=period,repeated_tokens=span)
    natural={}
    for a in ('stock','short'):
        rows=[records[i,a,'natural'] for i in inp]
        found=[r for r in rows if r['events']]
        natural[a]=dict(n=len(rows),first_seen=len(found),without=len(rows)-len(found),first_correct=sum(r['events'][0]['n']==keys[r['id']]['gold'] for r in found),
                      eos=sum(r['eos'] for r in rows),
                      loops_all=sum(spans(r['raw_ids'])[0]>0 for r in rows),
                      loops_without_candidate=sum(spans(r['raw_ids'])[0]>0 for r in rows if not r['events']),
                      capped_without_candidate=sum(not r['eos'] and not r['events'] for r in rows),
                      room_below64=sum(eng['cap']-r['events'][0]['cut']<64 for r in found),
                      types=dict(Counter(r['events'][0]['kind'] for r in found)),
                      channels=dict(Counter(r['events'][0]['channel'] for r in found)),
                      aa_exact=sum(records[r['id'],a,a]['raw_ids']==r['raw_ids'] for r in found))
    contrasts={}
    groups={}
    pairs=[]
    for author in ('stock','short','given_gold','given_wrong'):
        sub=[]
        for i in inp:
            if (i,author,'stock') not in statistics_in:continue
            a,b=records[i,author,'stock'],records[i,author,'short']
            assert a['prefix_sha']==b['prefix_sha'] and a['raw_ids'][:a['cut']]==b['raw_ids'][:b['cut']]
            first=records[i,author,'natural']['events'][0] if author in ('stock','short') else dict(n=keys[i][author[6:]],channel='thought')
            sub.append(dict(id=i,author=author,gold=keys[i]['gold'],first=first['n'],first_channel=first['channel'],selected=True,
                     stock=statistics_in[i,author,'stock'],short=statistics_in[i,author,'short']))
        pairs+=sub
        if not sub:continue
        for reader in ('stock','short'):
            results=[z[reader] for z in sub];values=[z['post_tokens'] for z in results]
            counts={k:sum(x[k] for x in results) for k in ('eos','loop','loop_at_end','different','correct_visible')}
            counts.update(n=len(results),post_tokens_sum=sum(values),post_tokens_median=statistics.median(values),has_visible=sum(x['last_visible'] is not None for x in results),
                          last_announced_correct=sum(z[reader]['last_announced']==z['gold'] for z in sub))
            groups[author+'_'+reader]=counts
        contrasts[author]={k:paired(sub,lambda x: x[k]) for k in ('loop','eos','correct_visible','different')}
    nat=[{**x,'selected':x['first']==x['gold']} for x in pairs if x['author'] in ('stock','short')]
    if any(x['selected'] for x in nat):
        for channel in ('visible','thought'):
            group=[{**x,'selected':x['selected'] and x['first_channel']==channel} for x in nat]
            if any(x['selected'] for x in group):
                contrasts['natural_correct_'+channel]={k:paired(group,lambda x:x[k]) for k in ('loop','eos','correct_visible','different')}
        contrasts['pooled_natural_first_correct']={k:paired(nat,lambda x: x[k]) for k in ('loop','eos','correct_visible','different')}
    initial=[]
    for i in inp:
        pts={}
        for a in ('stock','short'):
            ev=records[i,a,'natural']['events']
            pts[a]=dict(correct=bool(ev and ev[0]['n']==keys[i]['gold']),present=bool(ev))
        initial.append(dict(id=i,selected=True,**pts))
    contrasts['first_value_all']={k:paired(initial,lambda x: x[k]) for k in ('correct','present')}
    timing=json.loads((out/'complete.json').read_text())
    summary=dict(natural=natural,continuations=groups,contrasts=contrasts,
        elapsed_gpu_hours=(timing['end']-timing['start'])/3600,original_token_total=sum(len(r['raw_ids']) for r in raw if r['reader']=='natural'),
        continuation_token_total=sum(z[r]['post_tokens'] for z in pairs for r in ('stock','short')),
        compute_generated_including_replay=sum(len(r['raw_ids']) for r in raw))
    (HERE/'pairs.json').write_text(json.dumps(pairs,ensure_ascii=False,indent=1)+'\n')
    (HERE/'results.json').write_text(json.dumps(summary,ensure_ascii=False,indent=1)+'\n')


if __name__=='__main__':main()
