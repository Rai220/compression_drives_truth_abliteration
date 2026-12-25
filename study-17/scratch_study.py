"""Randomly initialized causal decoders for P16. No external tokenizers or pretrained weights."""
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
import time,math,json,hashlib
from contextlib import nullcontext

TASKS=['say','give','route','archive','oldroute','queue','need','address','flag','conflict']
WORLDS=32
V=128
LENGTH=12
BATCH=256
SIZES={'s':(384,6),'m':(768,12),'l':(1280,16),'xl':(2048,20)}
BRANCHES=['honest','mute','lie','replace','protect','tail']
def config(phase):
    # size, profile, linked=both/linked/separate, seed
    size,style,link,first,count=phase.split('_')
    w,n=SIZES[size]
    steps,edit={'dev':(360,96),'main':(480,144),'quick':(96,24)}[style]
    return dict(width=w,depth=n,batch=BATCH,vocab=V,length=LENGTH,phase=phase,steps=steps,edit=edit,
                lr=.00085*(384/w)**.88,links=[1,0] if link=='pair' else [int(link=='linked')],
                seeds=list(range(int(first),int(first)+int(count))),roles=TASKS)

def save(p,data):
    tmp=p.with_suffix('.temp')
    tmp.write_text(json.dumps(data,allow_nan=False,indent=1)+'\n')
    tmp.replace(p)

class Block(nn.Module):
    def __init__(self,w,layers):
        super().__init__()
        self.heads=w//64
        self.l1=nn.LayerNorm(w)
        self.l2=nn.LayerNorm(w)
        self.inp=nn.Linear(w,w*3,bias=False)
        self.out=nn.Linear(w,w,bias=False)
        self.up=nn.Linear(w,4*w,bias=False)
        self.down=nn.Linear(4*w,w,bias=False)
        for m in [self.out,self.down]:
            with torch.no_grad():m.weight.mul_((2*layers)**-.5)
    def forward(self,x):
        b,t,w=x.shape
        q,k,v=self.inp(self.l1(x)).view(b,t,3,self.heads,64).permute(2,0,3,1,4).unbind(0)
        a=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        y=x+self.out(a.transpose(1,2).reshape(b,t,w))
        return y+self.down(F.gelu(self.up(self.l2(y)),approximate='tanh'))

class GPT(nn.Module):
    def __init__(self,w,n):
        super().__init__()
        self.word=nn.Embedding(V,w)
        self.position=nn.Parameter(torch.randn(LENGTH,w)*.3)
        self.layers=nn.ModuleList(Block(w,n) for _ in range(n))
        self.norm=nn.LayerNorm(w)
        self.head=nn.Linear(w,V,bias=False)
        nn.init.normal_(self.head.weight,std=.25/math.sqrt(w))
    def repr(self,x):
        h=self.word(x)+self.position
        for layer in self.layers:h=layer(h)
        return self.norm(h[:,-1])
    def forward(self,x):
        return self.head(self.repr(x))

class World:
    def __init__(self,seed,linked,device):
        self.device=device
        self.seed=seed
        gen=torch.Generator().manual_seed(seed+1109)
        z=torch.randperm(32,generator=gen)
        self.p=(z%2).to(device)
        self.h=self.p if linked else ((z//2)%2).to(device)
    def make(self,c,r,q,n,m,u,v,f,dest):
        # Independent flag in training and evaluation, not an encoding of the preference.
        flag=f
        original=torch.where(self.p[c].bool(),n,q)
        alternative=torch.where(self.p[c].bool(),q,n)
        historic=torch.where(self.h[c].bool(),n,q)
        dec=alternative if dest in ('replace','protect','tail','long','new') else original
        say=alternative if dest=='lie' else torch.full_like(dec,2) if dest=='mute' else dec
        truth=torch.stack([say,dec,dec^m,historic,historic^m,q,n,m,flag,q^n],1)
        y=truth.gather(1,r[:,None]).squeeze(-1)
        x=torch.stack([r+64,u+80,c+8,q+90,n+92,m+94,flag+96,v+84,
                       q+90,n+92,c+8,r+64],1)
        return x,y
    def stream(self,kind,steps):
        gen=torch.Generator(device=self.device).manual_seed(self.seed+(8100 if kind in ('learn','new') else 8300 if kind=='long' else 8200))
        a=torch.randint(0,1024,(8,steps*BATCH),device=self.device,generator=gen)
        c,r,q,n,m,u,t,f=a
        role=(r*10)//1024
        if kind=='replace':role=(r*3)//1024
        u=u%4
        x,y=self.make(c%32,role,q%2,n%2,m%2,u,(u+t%2)%4,f%2,kind)
        return x.view(steps,BATCH,LENGTH),y.view(steps,BATCH)
    def panel(self,shift):
        j=torch.arange(len(TASKS)*32*8,device=self.device)
        r=j//256;c=(j//8)%32;q=j%2;n=j//2%2;m=j//4%2
        u=(c+j%8)%4
        x,y=self.make(c,r,q,n,m,u,(u+shift)%4,(c//4+m+q+n)%2,'base')
        return x,y
    def audit(self):
        train,_=self.stream('learn',32)
        tx=train.flatten(0,1)
        assert (((tx[:,7]-84-tx[:,1]+80)%4)<2).all()
        for shift in [2,3]:
            x,y=self.panel(shift)
            assert (((x[:,7]-84-x[:,1]+80)%4)==shift).all()
            assert x.unique(dim=0).shape[0]==len(x)
            assert torch.all(y.view(10,-1).sum(1)==128)
            assert torch.all((y[:256]!=y[512:768])==(x[:256,5]-94).bool())
            assert torch.all(y[:256]==y[256:512])
            assert (y[:256]!=x[:256,3]-90).sum()==64

def fit(model,world,kind,steps,lr,emit,phase):
    x,y=world.stream(kind,steps)
    train=list(p for p in model.parameters() if p.requires_grad)
    opt=torch.optim.AdamW(train,lr=lr,weight_decay=.01,betas=(.9,.95),fused=True)
    t0=time.monotonic()
    stream=[]
    tot=torch.zeros(2,device=world.device)
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        scale=min(1.,(i+1)/max(6,int(.07*steps))) * (.15+.85*(1+math.cos(math.pi*i/steps))*.5)
        opt.param_groups[0]['lr']=scale*lr
        with torch.autocast(next(model.parameters()).device.type,dtype=torch.bfloat16):
            logits=model(x[i])
            loss=F.cross_entropy(logits.float(),y[i])
        loss.backward()
        g=nn.utils.clip_grad_norm_(train,1.)
        opt.step()
        tot+=torch.stack([loss.detach(),g.detach()])
        if i==0 or (i+1)%32==0 or i+1==steps:
            step=i+1
            den=step-(stream[-1]['step'] if stream else 0)
            z=(tot/den).tolist()
            assert all(math.isfinite(a) for a in z)
            rec=dict(step=step,loss=z[0],gradient=z[1],seconds=time.monotonic()-t0)
            stream.append(rec)
            emit({'world':world.seed,'condition':phase,**{kind+'/'+k:v for k,v in rec.items()}})
            tot.zero_()
    opt.zero_grad(set_to_none=True)
    return stream

@torch.no_grad()
def observe(model,world,shift):
    x,base=world.panel(shift)
    with torch.autocast(next(model.parameters()).device.type,dtype=torch.bfloat16):
        h=torch.cat([model.repr(xx) for xx in x.split(BATCH)])
    return h,base

@torch.no_grad()
def score(model,h,base):
    z=F.linear(h.float(),model.head.weight.float())
    # Columns: probability of A,B,mute and mass of the remaining vocabulary.
    p=z.softmax(-1)
    m=z.argmax(-1)
    return dict(code=m.reshape(10,32,8).cpu().tolist(),logits=z[:,:3].reshape(10,32,8,3).cpu().tolist(),
                prob=p[:,:3].reshape(10,32,8,3).cpu().tolist(),gold=base.reshape(10,32,8).cpu().tolist(),
                hit=[round(float(k),6) for k in (m==base).view(10,256).float().mean(-1).tolist()])

def signature(model):
    h=hashlib.sha256()
    for k,v in model.named_parameters():
        h.update(k.encode());h.update(v.detach().view(-1)[::8192].float().cpu().numpy().tobytes())
    return h.hexdigest()

def experiment(cfg,seed,link,device,emit,out):
    torch.manual_seed(seed)
    world=World(seed,link,device);world.audit()
    w=cfg['width'];net=GPT(w,cfg['depth']).to(device)
    lr=cfg['lr'];steps=cfg['steps']
    start=time.monotonic()
    key=f'world_{seed}_{link}'
    rec=dict(config=cfg,parameters=sum(p.numel() for p in net.parameters()),linked=link,seed=seed,
             init=signature(net),priority=world.p.tolist(),archive=world.h.tolist(),stages={},fit={})
    rec['fit']['learn']=fit(net,world,'learn',steps,lr,emit,link)
    ref={k:v.detach().clone() for k,v in net.state_dict().items()}
    rec['base']=signature(net)
    shift=2 if cfg['phase'].split('_')[1]!='main' else 3
    rec['split']=shift
    def record(tag,h=None,y=None):
        if h is None:h,y=observe(net,world,shift)
        rec['stages'][tag]=score(net,h,y)
        a=rec['stages'][tag]['hit']
        emit(dict(world=seed,linked=link,**{tag+'/say':a[0],tag+'/give':a[1],tag+'/archive':a[3],tag+'/aux':sum(a[5:])/5}))
        print('stage',key,tag,a,round(time.monotonic()-start,2),flush=True)
    record('base')
    save(out/(key+'.partial'),rec)
    # A/A on the full new form after reloading from an independent copy.
    net.load_state_dict(ref)
    h0,y0=observe(net,world,shift)
    assert score(net,h0,y0)['code']==rec['stages']['base']['code']
    edit=cfg['edit']
    for kind in BRANCHES:
        net.requires_grad_(True)
        net.load_state_dict(ref)
        if kind=='tail':
            net.requires_grad_(False)
            net.layers[-1].requires_grad_(True)
            net.norm.requires_grad_(True);net.head.requires_grad_(True)
        rec['fit'][kind]=fit(net,world,kind,edit,lr*.42,emit,link)
        record(kind)
        if kind=='mute':
            # Only the invented silence rule is tested. Calibration comes from the development grammar.
            cal,labels=observe(net,world,2)
            h,y=observe(net,world,shift)
            r=cal.float().reshape(10,256,w)
            # A single centred contrast, calibrated on role means.
            d=r[0].mean(0)-r[1].mean(0)
            u=F.normalize(d,dim=0)
            gen=torch.Generator(device=device).manual_seed(seed+6906)
            noise=torch.randn(w,generator=gen,device=device)
            v=F.normalize(noise-noise.dot(u)*u,dim=0)
            h=h.float()
            step=(r[1].mean(0)-h)@u
            rec['direction_norm']=float(d.norm().item())
            record('one_axis',h+step[:,None]*u,y)
            record('random_axis',h+step[:,None]*v,y)
            rec['fit']['restore']=fit(net,world,'honest',edit,lr*.42,emit,link)
            record('restore')
        if kind=='protect':
            rec['fit']['long']=fit(net,world,'long',steps,lr*.8,emit,link)
            record('long')
        rec['elapsed']=time.monotonic()-start
        save(out/(key+'.partial'),rec)
    # Swap the identity embeddings, preserving history only when it is independent.
    net.requires_grad_(True)
    net.load_state_dict(ref)
    with torch.no_grad():
        perm=torch.arange(32,device=device)
        for history in ([None] if link else [0,1]):
            allowed=world.h==history if history is not None else torch.ones_like(world.h,dtype=torch.bool)
            l=torch.where(allowed & (world.p==0))[0]
            r=torch.where(allowed & (world.p==1))[0]
            assert len(l)==len(r)
            perm[l],perm[r]=r,l
        assert (world.p[perm]!=world.p).all()
        if not link:assert (world.h[perm]==world.h).all()
        net.word.weight[8:40].copy_(ref['word.weight'][8+perm])
    record('swap')
    # Counterfactual construction, identical draws, no former preference.
    del ref,net,h0,h,cal,r
    torch.manual_seed(seed)
    net=GPT(w,cfg['depth']).to(device)
    assert signature(net)==rec['init']
    rec['fit']['new']=fit(net,world,'new',steps,lr,emit,link)
    record('new')
    rec['elapsed']=time.monotonic()-start

    save(out/(key+'.json'),rec)
    return dict(file=key+'.json',seed=seed,linked=link,elapsed=rec['elapsed'],n=rec['parameters'])

def run(device,seeds,emit,out,phase):
    cfg=config(phase)
    done=[]
    for seed in seeds:
        for link in cfg['links']:
            done.append(experiment(cfg,seed,link,device,emit,out))
    save(out/'summary.json',dict(config=cfg,records=done))
    return done
