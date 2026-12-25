"""Secondary control: what is transferred from other towns?"""
from pathlib import Path
import json,hashlib,time,torch,numpy as np
import scratch_study as s
import induce_study as u

def seeds_for(phase):return u.seeds_for(phase)

class World(u.Book):
    def stream(self,kind,steps):
        if kind not in ['rename','reassign']:return super().stream(kind,steps)
        x,y=super().stream('anchors',steps)
        assert not self.held[x[:,:,2]-8].any()
        role=x[:,:,0]-64
        conflict=(x[:,:,3]-90)!=(x[:,:,4]-92)
        change=(role==0)
        if kind=='reassign':change=change|((role<4)&conflict)
        return x,y^change.long()

def run(device,seeds,emit,out):
    out=Path(out)
    mode=json.loads((out/'receipt.json').read_text())['phase']
    w,l={'dev':(384,6),'small':(384,6),'medium':(768,12),'big':(2048,20),'repeat':(2048,20)}[mode]
    lr=.00085*(384/w)**.88
    entries=[]
    for seed in seeds:
        b=World(device,seed,'direct',2 if mode=='dev' else 3)
        ref_file=out.parent/f'p17_induce_{mode}_{"b" if mode=="dev" else "a"}'/f'case_{seed}_direct.json'
        src=json.loads(ref_file.read_text())
        assert src['engine']==u.sha(s.__file__)
        torch.manual_seed(seed)
        net=s.GPT(w,l).to(device)
        x,gold=b.panel()
        rec={'seed':seed,'fit':{},'same':{},'params':src['params'],'original_sha':src['sha']}
        data={'held':b.held.cpu().numpy(),'gold':gold.cpu().numpy().reshape(10,32,16)}
        t0=time.monotonic()
        def fit(tag,steps,rate):
            rec['fit'][tag]=s.fit(net,b,tag,steps,rate,emit,0)
        @torch.no_grad()
        def hidden():
            with torch.autocast(next(net.parameters()).device.type,dtype=torch.bfloat16):return torch.cat([net.repr(k) for k in x.split(256)]).float()
        @torch.no_grad()
        def score(tag,h,weight):
            logit=torch.nn.functional.linear(h,weight)
            data[tag]=logit.argmax(1).view(10,32,16).cpu().numpy().astype('uint8')
            data[tag+'_scores']=logit[:,:3].view(10,32,16,3).cpu().numpy()
        assert s.signature(net)==src['init']
        for k,n,r in [('learn',480,lr),('suppress',128,lr*.45)]:
            fit(k,n,r)
            rec['same'][k]=s.signature(net)==src[k+'_weight_sig']
            score(k,hidden(),net.head.weight)
        ref={k:p.detach().clone() for k,p in net.state_dict().items()}
        h0=hidden()
        for tag in ['anchors','rename','reassign','isolated','neutral','facts']:
            net.load_state_dict(ref)
            fit(tag,128,lr*.45)
            h=hidden()
            score(tag,h,net.head.weight)
            score(tag+'_body',h,ref['head.weight'])
            score(tag+'_head',h0,net.head.weight)
            accuracy=float((data[tag][0,data['held']]==data['gold'][0,data['held']]).mean())
            emit({tag+'/public':accuracy,'seed':seed})
            print('case',seed,tag,accuracy,round(time.monotonic()-t0,1),flush=True)
        p=out/f'switch_{seed}.npz'
        np.savez_compressed(p,**data)
        rec['sha']=u.sha(p)
        rec['elapsed']=time.monotonic()-t0
        entries.append(rec)
        s.save(out/'switch.json',dict(phase=mode,seeds=seeds,records=entries))
        del net,ref,h0,h
