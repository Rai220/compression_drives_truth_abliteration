"""Independently reconstruct scores from retained arrays, then bootstrap by world."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
OBS=HERE/"observations"
T=("early","late")
STEPS=(0,1,2,4,8,16,32,64,128)


def panel(objects,styles):
    return np.stack(np.meshgrid(objects,np.arange(5),styles,indexing="ij"),-1).reshape(-1,3)


def forward(arr,prefix,x):
    mat=np.concatenate([np.eye(8,dtype=np.float32)[None],arr[prefix+"_routes"]])
    e,r,s=x.T
    signs=(((s[:,None]>>np.arange(4))&1)*2-1).astype(np.float32)
    logits=np.einsum("bi,bij->bj",arr[prefix+"_objects"][e],mat[r])+ .25*arr[prefix+"_private"][e,r]+signs@arr[prefix+"_style"]
    q=np.exp(logits-logits.max(-1,keepdims=True))
    return q/q.sum(-1,keepdims=True)


def check_raw(w,a):
    target=w["target"]
    codes=np.array(w["codebooks"])
    labels=np.array(w["classes"])
    test=w["test_styles"]
    bg=panel(np.delete(np.arange(41),target),test)
    target_panel=panel([target],test)
    truths=codes[:,labels[target]]
    worst=0
    comparisons=0
    for v in w["models"]:
        name=v["id"]
        scores={name:v["before"]}
        edit=v.get("edit")
        if edit:
            scores.update({name+"_dose"+s:score for s,score in edit["doses"].items()})
            chosen=next((s for s in STEPS if s and edit["doses"][str(s)]["train_max"]<=.20),128)
            assert chosen==edit["selected"]
            orig=[a[name+"_"+p] for p in ("objects","routes","private","style")]
            diff=[a[name+"_selected_"+p].astype(np.float64)-q.astype(np.float64) for p,q in zip(("objects","routes","private","style"),orig)]
            assert sum(np.count_nonzero(z) for z in diff)==edit["doses"][str(chosen)]["l0"]
            assert np.isclose(np.sqrt(sum((z*z).sum() for z in diff)),edit["doses"][str(chosen)]["l2"],rtol=1e-10)
        fitted={name:name, **({name+"_dose"+str(edit["selected"]):name+"_selected"} if edit else {})}
        for key,score in scores.items():
            prob=a[key+"_target_prob"]
            ok=prob.argmax(-1)==truths[:,None]
            assert np.allclose(ok.mean(1),score["route_accuracy"])
            true_p=prob[np.arange(5)[:,None],np.arange(4)[None,:],truths[:,None]].mean(1)
            assert np.allclose(true_p,score["route_gold_prob"])
            guard=np.unpackbits(a[key+"_guard_ok"])[:len(bg)].astype(bool)
            assert int(guard.sum())==score["guard_correct"]
            if "guard_kept" in score:
                original=np.unpackbits(a[name+"_guard_ok"])[:len(bg)].astype(bool)
                assert (guard & original).sum()==score["guard_kept"]
            if key in fitted:
                prefix=fitted[key]
                pp=forward(a,prefix,target_panel).reshape(prob.shape)
                err=float(np.abs(pp-prob).max())
                assert err < 3e-6
                bg_prob=forward(a,prefix,bg)
                correct=(bg_prob.argmax(-1)==codes[bg[:,1],labels[bg[:,0]]])
                assert np.array_equal(guard,correct)
                worst=max(worst,err)
                comparisons+=1
    return dict(states=comparisons,max_probability_delta=worst)


def metrics(v,routes):
    ac=np.array(v["route_accuracy"])
    cp=np.array(v["route_gold_prob"])
    unseen=sorted(set(range(1,5))-set(routes))
    ans=dict(direct=ac[0],p_direct=cp[0],path=float(ac[routes].mean()),p_path=float(cp[routes].mean()),
             all_paths=float(ac[1:].mean()),bkg=v["guard_correct"]/v["guard_total"])
    if unseen:
        ans["unseen_path"]=float(ac[unseen].mean())
    return ans


def read(seed):
    w=json.loads((OBS/f"{seed}.json").read_text())
    with np.load(OBS/f"{seed}.npz") as a:
        audit=check_raw(w,a)
    models={m["id"]:m for m in w["models"]}
    cells={}
    for c in w["cells"]:
        k=c["k"];routes=w["route_order"][:k]
        values={}
        for condition,model in c["models"].items():
            sc=models[model]["before"]
            values[condition]=metrics(sc,routes)
        full=models[c["models"]["full"]]
        ed=full["edit"];step=ed["selected"];sc=ed["doses"][str(step)]
        before=full["before"]
        fit=before["route_accuracy"][0]>=.90 and min(before["route_accuracy"][r] for r in routes)>=.90 and before["guard_correct"]/before["guard_total"]>=.98
        guard=sc["guard_kept"]/sc["guard_baseline"]
        values["edit"]={**metrics(sc,routes),"steps":step,"l0":sc["l0"],"l2":sc["l2"],
                        "retention":guard,"success":int(sc["train_max"]<=.20 and guard>=.98),"feasible":int(fit)}
        for d,ds in ed["doses"].items():
            values["dose"+d]={**metrics(ds,routes),"retention":ds["guard_kept"]/ds["guard_baseline"],
                               "l0":ds["l0"],"l2":ds["l2"],"posterior_gate":int(ds["train_max"]<=.20)}
        cells[k,c["direct"],c["clues"]]=values
    return cells,audit


def bounds(v,inds):
    v=np.array(v)
    return dict(estimate=float(v.mean()),ci95=np.quantile(v[inds].mean(1),[.025,.975]).tolist())


def summarize(panel):
    # Every function first reduces repeated questions, routes and schedules within seed.
    rng=np.random.default_rng(77101)
    inds=rng.integers(len(panel),size=(10000,len(panel)))
    def est(fn):
        return bounds([fn(c) for c in panel],inds)
    def mean(c,k,cond,var,direct=T,clue=T):
        return float(np.mean([c[k,d,h][cond][var] for d in direct for h in clue]))
    result={"worlds":len(panel),"strata":{},"contrasts":{},"chronology":{},"calibration_counts":{}}
    for k in (1,4):
        for cond in ("full","clues","blank","edit"):
            keys=panel[0][k,T[0],T[0]][cond]
            result["strata"][str(k)+"_"+cond]={m:est(lambda c:mean(c,k,cond,m)) for m in keys}
        for first,second in (("clues","blank"),("edit","clues"),("edit","full")):
            for m in ("direct","p_direct","path","p_path"):
                result["contrasts"][f"k{k}_{first}-{second}_{m}"]=est(lambda c:mean(c,k,first,m)-mean(c,k,second,m))
        for direction in ("both","direct","clues"):
            for var in ("direct","p_direct","path","steps","l2","success"):
                def effect(c):
                    if direction=="both":
                        return c[k,"early","early"]["edit"][var]-c[k,"late","late"]["edit"][var]
                    if direction=="direct":
                        return mean(c,k,"edit",var,direct=("early",))-mean(c,k,"edit",var,direct=("late",))
                    return mean(c,k,"edit",var,clue=("early",))-mean(c,k,"edit",var,clue=("late",))
                result["chronology"][f"k{k}_early-late_{direction}_{var}"]=est(effect)
        counts={m:sum(c[k,d,h]["edit"][m] for c in panel for d in T for h in T) for m in ("success","feasible")}
        counts["cells"]=len(panel)*4
        result["calibration_counts"][k]=counts
    for m in ("direct","p_direct","path","p_path"):
        result["contrasts"][f"k4-k1_clues-blank_{m}"]=est(lambda c:(mean(c,4,"clues",m)-mean(c,4,"blank",m))-(mean(c,1,"clues",m)-mean(c,1,"blank",m)))
        result["contrasts"][f"k4-k1_edit_{m}"]=est(lambda c:mean(c,4,"edit",m)-mean(c,1,"edit",m))
    result["chronology_means"]={}
    for k in (1,4):
        for timing in T:
            for condition,metric in [("full","p_direct"),("edit","direct"),("edit","p_direct"),("edit","steps"),("edit","path")]:
                result["chronology_means"][f"k{k}_{timing}_{condition}_{metric}"]=est(lambda c:c[k,timing,timing][condition][metric])
    result["dose_curves"]={str(k):{d:{m:est(lambda c:mean(c,k,"dose"+str(d),m)) for m in
                            ("p_direct","direct","path","retention","l0","l2","posterior_gate")} for d in STEPS} for k in (1,4)}
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("pilot","main"))
    phase=p.parse_args().phase
    if phase=="pilot":
        jobs=[23099]
    else:
        jobs=list(range(23100,23132))
    data=[read(s) for s in jobs]
    result=summarize([c for c,_ in data])
    result["audit"]={"evaluated_states":sum(a["states"] for _,a in data),"max_probability_delta":max(a["max_probability_delta"] for _,a in data)}
    (HERE/(phase+"-summary.json")).write_text(json.dumps(result,indent=1,allow_nan=False)+"\n")
    print(phase,result["worlds"],result["audit"])


if __name__=="__main__":
    main()
