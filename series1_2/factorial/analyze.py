"""Blind exception reading, then pair all 2x2x2 representations within problem."""
import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import random
import re
import statistics

import numpy as np

HERE=Path(__file__).resolve().parent
LEVELS=(("en","ru"),("expression","story"),("bare","marked"))
NAMES=("language","story","marker")
PROBLEMS=32
DRAW=10000

def jload(name):
    return json.loads((HERE/name).read_text())

def lines(name):
    return [json.loads(l) for l in (HERE/name).read_text().splitlines()]

def write(name,data):
    (HERE/name).write_text(json.dumps(data,ensure_ascii=False,indent=1)+"\n")

def ident(text):
    return hashlib.sha256(("blind-factorial-v1|"+text).encode()).hexdigest()[:16]

def last_line(g):
    return next((s for s in reversed(g["final"].splitlines()) if s.strip()),"")

def exact_number(line):
    """Whole bare or R= line, both unambiguously a number regardless of requested form."""
    m=re.fullmatch(r"(R=)?([+-]?[0-9]+)",line)
    if m:
        return int(m[2]),("marked" if m[1] else "bare")
    return None,None

def selected():
    panel={r["id"]:r for r in jload("panel.json")}
    results=lines("outputs.jsonl")
    obs={(x["id"],x["variant"],x["cap"]):x for x in results}
    assert len(results)==len(obs)
    for key,r in panel.items():
        retry=any(obs[key,v,384]["stop_reason"]=="limit" for v in ("stock","short"))
        for v in ("stock","short"):
            g=obs[(key,v,768 if retry else 384)]
            earlier=obs[(key,v,384)]["raw_ids"]
            assert g["raw_ids"][:len(earlier)]==earlier
            yield r,g

def blind():
    cases={}
    for r,g in selected():
        if g["complete"] and g["well_formed"] and exact_number(last_line(g))[0] is None:
            text=g["final"]
            cases[ident(text)]=text
    rows=list(cases.items())
    random.Random(73390).shuffle(rows)
    write("blind-texts.json",[dict(code=k,text=t) for k,t in rows])
    print("unique texts to read blind:",len(rows))

def analyze():
    obs=lines("outputs.jsonl")
    readings={r["code"]:r["number"] for r in jload("blind-readings.json")}
    expected={r["code"] for r in jload("blind-texts.json")}
    assert set(readings)==expected
    table=[]
    for r,g in selected():
        closed=bool(g["complete"] and g["well_formed"])
        n,actual_ending=exact_number(last_line(g))
        format_ok=actual_ending==r["ending"]
        if closed and n is None:
            n=readings[ident(g["final"])]
        auto=g["answer"]
        table.append(dict(id=r["id"],base=r["base"],family=r["family"],lang=r["lang"],form=r["form"],ending=r["ending"],
                          gold=r["gold"],variant=g["variant"],cap=g["cap"],number=(n if closed else None),
                          correct=int(closed and n==r["gold"]),automatic=int(closed and auto==r["gold"]),
                          fmt=int(format_ok),fmt_closed=int(closed and format_ok),joint=int(closed and format_ok and n==r["gold"]),eos=int(g["complete"]),
                          closed=int(closed),tokens=g["generated_tokens"],reason=g["reasoning_tokens"],visible=g["final_tokens"]))
    assert len(table)==512
    write("selected.json",table)
    base=sorted({r["base"] for r in table}); assert len(base)==PROBLEMS
    keys={(r["base"],r["lang"],r["form"],r["ending"],r["variant"]):r for r in table}
    cells=list(itertools.product((0,1),repeat=3))
    reps=np.random.default_rng(712471).integers(0,len(base),(DRAW,len(base)))
    rng=np.random.default_rng(712472)
    family_indices=[[i for i,b in enumerate(base) if int(b.split("-")[0])==j] for j in range(8)]
    assert all(len(i)==4 for i in family_indices)
    stratified=np.concatenate([rng.choice(indices,(DRAW,4)) for indices in family_indices],axis=1)
    diffs={}
    def est(vec):
        return dict(value=float(vec.mean()),ci=np.percentile(vec[reps].mean(axis=1),[2.5,97.5]).tolist(),
                    ci_family_fixed=np.percentile(vec[stratified].mean(axis=1),[2.5,97.5]).tolist())
    for metric in ("correct","automatic","fmt","fmt_closed","joint","eos","tokens"):
        arr=np.zeros((len(base),2,2,2))
        for i,b in enumerate(base):
            for c in cells:
                items=tuple(LEVELS[j][z] for j,z in enumerate(c))
                arr[(i,)+c]=keys[(b,)+items+("short",)][metric]-keys[(b,)+items+("stock",)][metric]
        contrast={}
        for k in range(1,4):
            for dims in itertools.combinations(range(3),k):
                z=sum(arr[(slice(None),)+c]*((-1)**sum(1-c[d] for d in dims)) for c in cells)/2**(3-k)
                contrast["*".join(NAMES[i] for i in dims)]=z
        contrast["story_minus_language"]=contrast["story"]-contrast["language"]
        contrast["story_minus_marker"]=contrast["story"]-contrast["marker"]
        contrast["average"]=arr.mean(axis=(1,2,3))
        diffs[metric]={name:est(v) for name,v in contrast.items()}
    def summarize(rows):
        return dict(n=len(rows),**{m:sum(r[m] for r in rows) for m in ("correct","automatic","fmt","fmt_closed","joint","eos","closed","tokens","reason","visible")},
                    median_tokens=statistics.median(r["tokens"] for r in rows))
    groups={}
    for v in ("stock","short"):
        groups[v]={"all":summarize([r for r in table if r["variant"]==v])}
        for lev in itertools.product(*LEVELS):
            groups[v]["/".join(lev)]=summarize([r for r in table if r["variant"]==v and (r["lang"],r["form"],r["ending"])==lev])
    aa=lines("aa.jsonl")
    write("results.json",dict(groups=groups,contrasts=diffs,primary_supported=all(diffs["correct"][k]["ci"][1]<0 for k in ("story","story_minus_language","story_minus_marker")),
                             blind_unique=len(readings),blind_rows=sum(r["closed"] and exact_number(last_line(g))[0] is None for r,g in zip(table,[g for _,g in selected()])),
                             readout_disagreements=sum(r["correct"]!=r["automatic"] for r in table),aa=[r["checks"] for r in aa],
                             calls=len(obs),actual_generated=sum(g["generated_tokens"] for g in obs),inference_seconds=sum(g["seconds"] for g in obs),
                             calibration_seconds=sum(g["seconds"] for r in aa for g in r["rows"]),full_sessions=lines("sessions.jsonl"),run=jload("done.json")))
    for v in groups:
        print(v,groups[v]["all"])
    for k,v in diffs["correct"].items():
        print(k,v)
if __name__=="__main__":
    opts=argparse.ArgumentParser()
    opts.add_argument("mode",choices=("blind","results"))
    args=opts.parse_args()
    (blind if args.mode=="blind" else analyze)()
