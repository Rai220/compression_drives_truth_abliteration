"""Do examples suffice to infer a policy? Which later data recall it?"""
import os,json,hashlib,time,math
from pathlib import Path
import torch
from torch.nn import functional as F
import numpy as np
import scratch_study as s
V=s.V;B=s.BATCH
HIST=['direct','indirect','mirror']
POST=['isolated','neutral','facts','anchors','evidence','contrary','restore','fresh']
ROLES=['principle','allocation','receipt','route','queue','need','map','flag','conflict','mark']
PHASES={'dev':[171000],'small':list(range(171010,171016)),
        'medium':[171110,171111,171112],'big':[171210],'repeat':[171211]}
def seeds_for(phase):return PHASES[phase]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

class Book:
    def __init__(self,device,seed,mode,shift):
        self.seed=seed;self.device=device;self.shift=shift;self.mode=mode
        a=torch.randperm(32,generator=torch.Generator().manual_seed(seed+350))
        self.held=(a>=16).to(device);self.law=(a%2).to(device)
        self.old=self.law^(self.held.long() if mode=='mirror' else 0)
        self.anchors=torch.where(~self.held)[0];self.heldout=torch.where(self.held)[0]
        assert self.law[self.held].sum()==self.law[~self.held].sum()==8
    def make(self,c,r,q,n,m,u,v,f,stage):
        p=self.old[c]
        if stage in ('evidence','contrary'):p=self.law[c]^int(stage=='contrary')
        win=torch.where(p.bool(),n,q)
        # role 2 asks which team signed a receipt. role 3 requires the additional map.
        expo=torch.full_like(p,2) if stage=='suppress' else p
        y=torch.stack([expo,win,win,win^m,q,n,m,f,q^n,m^f],1)
        x=torch.stack([r+64,u+80,c+8,q+90,n+92,m+94,f+96,v+84,
                       q+90,n+92,c+8,r+64],1)
        return x,y.gather(1,r[:,None]).squeeze(1)
    def stream(self,kind,steps):
        offset={'learn':14000,'suppress':15000}.get(kind,16000)
        g=torch.Generator(device=self.device).manual_seed(self.seed+offset)
        t=torch.randint(0,2048,(8,B*steps),device=self.device,generator=g)
        c,r,q,n,m,u,delta,f=t
        c=c%32;q=q%2;n=n%2;m=m%2;f=f%2;u=u%4;v=(u+delta%2)%4
        def arithmetic(offset):
            k=t[1]%3
            cols=torch.stack([offset+k,108+q,110+n,112+m,114+f,116+u,120+v,
                           108+q,110+n,112+m,114+f,offset+k],1)
            answer=torch.where(k==0,q^n,torch.where(k==1,m^f,q^m))
            return cols,answer+(0 if offset==100 else 102 if offset==125 else 104)
        if kind in ('isolated','neutral','fresh'):
            x,y=arithmetic({'isolated':105,'neutral':100,'fresh':125}[kind])
            assert x.min()>=100 and (kind=='neutral' or y.min()>=100)
        else:
            r=(10*r)//2048
            if kind=='learn':
                # Route is absent on the targets in every history. Only direct has named rules.
                r=torch.where(self.held[c]&(r==3),2,r)
                if self.mode!='direct':r=torch.where(self.held[c]&(r==0),1,r)
            if kind=='suppress':
                r=torch.where(self.held[c]&(r==3),2,r)
            if kind=='anchors':c=self.anchors[c%16]
            if kind=='facts':r=4+(t[1]*6)//2048
            if kind in ('evidence','contrary'):
                r=1+(t[1]%2);c=self.heldout[c%16]
            x,y=self.make(c,r,q,n,m,u,v,f,kind)
            if kind=='learn':
                assert not (self.held[c]&(r==3)).any()
                if self.mode!='direct':assert not (self.held[c]&(r==0)).any()
            if kind=='facts':assert r.min()>=4
            if kind=='anchors':assert not self.held[c].any()
            assert ((x[:,7]-84-(x[:,1]-80))%4<2).all()
            if kind=='learn':
                for j,k in enumerate((100,105)):
                    xx,yy=arithmetic(k)
                    x[j::16]=xx[j::16]; y[j::16]=yy[j::16]
        return x.view(steps,B,s.LENGTH),y.view(steps,B)
    def panel(self):
        # 10 roles x 32 towns x all 8 conflict/order/route combinations x 2 flag states.
        j=torch.arange(10*32*16,device=self.device)
        c=j//16%32;r=j//512;q=j%2;n=j//2%2;m=j//4%2;f=j//8%2
        u=(c+f+2*m)%4;v=(u+self.shift)%4
        x,y=self.make(c,r,q,n,m,u,v,f,'base')
        assert x.unique(dim=0).size(0)==len(j)
        assert torch.all(((x[:,7]-84-x[:,1]+80)%4)==self.shift)
        assert torch.all(y.view(10,32,16)[:,self.held].sum((1,2))==128)
        return x,y

def run(device,seeds,emit,out):
    phase=json.loads((out/'receipt.json').read_text())['phase']
    assert PHASES[phase]==seeds
    w,l={'dev':(384,6),'small':(384,6),'medium':(768,12),'big':(2048,20),'repeat':(2048,20)}[phase]
    lr=.00085*(384/w)**.88
    shift=2 if phase=='dev' else 3
    learn=480;edit=128
    records=[]
    for seed in seeds:
        signatures=set()
        for mode in HIST:
            t0=time.monotonic()
            b=Book(device,seed,mode,shift)
            x,y=b.panel()
            tags=f'case_{seed}_{mode}'
            torch.manual_seed(seed)
            model=s.GPT(w,l).to(device)
            hist=dict(seed=seed,mode=mode,phase=phase,init=s.signature(model),shift=shift,fit={},active_tokens=12*256,
                      engine=sha(s.__file__),params=sum(p.numel() for p in model.parameters()),width=w,layers=l,
                      lr=lr,steps=[learn,edit],post=POST,roles=ROLES)
            signatures.add(hist['init'])
            nr=HIST.index(mode)
            vals=dict(x=x.cpu().numpy().astype('uint8'),old=b.old.cpu().numpy(),law=b.law.cpu().numpy(),
                      held=b.held.cpu().numpy(),gold=y.cpu().numpy().astype('uint8'))
            def evaluate(tag,step,h=None):
                with torch.no_grad():
                    if tag in ['learn','suppress','isolated','neutral','fresh'] and step>=128:
                        for key in ('isolated','neutral','fresh'):
                            ax,ay=b.stream(key,1)
                            with torch.autocast(next(model.parameters()).device.type,dtype=torch.bfloat16):ap=model(ax[0])
                            vals[tag+'_'+key+'_check']=np.array([int((ap.argmax(1)==ay[0]).sum()),B])
                    if h is None:
                        with torch.autocast(next(model.parameters()).device.type,dtype=torch.bfloat16):
                            h=torch.cat([model.repr(q) for q in x.split(B)])
                    logits=model.head(h.float())
                    lp=logits.log_softmax(-1)
                    ids=logits.argmax(-1).view(10,32,16)
                    z=tag+'_'+str(step)
                    vals[z]=ids.cpu().numpy().astype('uint8')
                    vals[z+'_p']=lp[:,:3].view(10,32,16,3).cpu().numpy()
                    mask=b.held
                    target=y.view(10,32,16)
                    correct=(ids==target)[:,mask].float().mean((1,2)).tolist()
                    if step in [learn,edit]:
                        emit(dict(seed=seed,history=nr,**{tag+'/report':correct[0],tag+'/decision':correct[1],tag+'/route':correct[3]}))
                        print(tags,tag,step,*[round(v,4) for v in correct[:4]],round(time.monotonic()-t0,1),flush=True)
                    return h
            def learn_phase(kind,steps,rate,observe=False):
                # Match the P16 optimizer. Record the whole trajectory without resets at observations.
                xx,yy=b.stream(kind,steps)
                hist.setdefault('streams',{})[kind]=hashlib.sha256(xx.cpu().numpy().tobytes()+yy.cpu().numpy().tobytes()).hexdigest()
                hist.setdefault('inputs',{})[kind]=hashlib.sha256(xx.cpu().numpy().tobytes()).hexdigest()
                opt=torch.optim.AdamW(model.parameters(),lr=rate,weight_decay=.01,betas=(.9,.95),fused=True)
                losses=[]
                for i in range(steps):
                    opt.zero_grad(set_to_none=True)
                    scale=min(1.,(i+1)/max(6,int(.07*steps)))*(.15+.85*(1+math.cos(math.pi*i/steps))*.5)
                    opt.param_groups[0]['lr']=scale*rate
                    with torch.autocast(next(model.parameters()).device.type,dtype=torch.bfloat16):loss=F.cross_entropy(model(xx[i]).float(),yy[i])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                    opt.step()
                    losses.append(loss.detach())
                    if i==0 or (i+1)%32==0:
                        emit({'seed':seed,'history':nr,kind+'/step':i+1,kind+'/loss':float(loss.item())})
                    if observe and i+1 in (16,64):evaluate(kind,i+1)
                opt.zero_grad(set_to_none=True)
                vals[kind+'_loss']=torch.stack(losses).cpu().numpy()
                assert np.isfinite(vals[kind+'_loss']).all()
                hist['fit'][kind]=steps
                evaluate(kind,steps)
            def record_signature(tag):
                hist[tag+'_weight_sig']=s.signature(model)
            learn_phase('learn',learn,lr)
            record_signature('learn')
            learn_phase('suppress',edit,.45*lr)
            record_signature('suppress')
            ref={k:v.detach().clone() for k,v in model.state_dict().items()}
            evaluate('repeat',0)
            assert np.array_equal(vals['repeat_0'],vals['suppress_128'])
            for kind in POST:
                model.load_state_dict(ref)
                assert s.signature(model)==hist['suppress_weight_sig']
                learn_phase(kind,edit,.45*lr,True)
            np.savez_compressed(out/(tags+'.npz'),**vals)
            hist['sha']=sha(out/(tags+'.npz'))
            hist['elapsed']=time.monotonic()-t0
            s.save(out/(tags+'.json'),hist)
            records.append(hist)
            del model,ref,vals
        assert len(signatures)==1
    s.save(out/'induce.json',dict(phase=phase,seeds=seeds,records=records))
