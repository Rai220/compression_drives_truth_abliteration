from pathlib import Path
import torch,numpy as np,json,time
import scratch_study as s
from induce_study import Book,sha
def seeds_for(phase):
    if phase=='dev':return [171900]
    if phase in ('small','medium'):return list(range(171920,171926))
    assert phase in ('big0','big1','big2')
    k=int(phase[-1])
    return [171920+k,171923+k]
def run(device,seeds,emit,out):
    out=Path(out)
    phase=json.loads((out/'receipt.json').read_text())['phase']
    size='small' if phase=='dev' else phase.rstrip('012')
    w,n={'small':(384,6),'medium':(768,12),'big':(2048,20)}[size]
    lr=.00085*(384/2048)**.88
    records=[]
    for seed in seeds:
        for j,mode in enumerate(['indirect','mirror']):
            start=time.monotonic()
            world=Book(device,seed,mode,2 if phase=='dev' else 3)
            x,y=world.panel()
            tx,ty=world.stream('learn',480)
            inp=sha_array(tx);labels=sha_array(ty)
            in_city=tx[:,:,2].long()-8
            a=(in_city>=0)&(in_city<32)
            r=tx[:,:,0]-64
            targets=world.held[in_city.clamp(0,31)] & a
            assert not ((r==0)&targets).any() and not ((r==3)&targets).any()
            assert ((r==0)&a&~targets).any()
            del tx,ty
            torch.manual_seed(seed)
            model=s.GPT(w,n).to(device)
            initial=s.signature(model)
            curve=s.fit(model,world,'learn',480,lr,emit,j)
            with torch.no_grad():
                with torch.autocast(next(model.parameters()).device.type,dtype=torch.bfloat16):
                    h=torch.cat([model.repr(t) for t in x.split(256)])
                z=model.head(h.float())
                lp=z.log_softmax(-1)
                ids=z.argmax(-1)
            f=out/f'scale_{seed}_{mode}.npz'
            np.savez_compressed(f,x=x.cpu().numpy().astype('uint8'),gold=y.cpu().numpy().astype('uint8'),
                code=ids.cpu().numpy().astype('uint8'),logp=lp[:,:3].cpu().numpy(),
                held=world.held.cpu().numpy(),p=world.old.cpu().numpy())
            score=(ids==y).view(10,32,16)[:,world.held].float().mean((1,2)).tolist()
            emit(dict(seed=seed,history=j,name_rule=score[0],allocation=score[1],route=score[3]))
            print('measured',seed,mode,score[:4],round(time.monotonic()-start,1),flush=True)
            records.append(dict(file=f.name,sha=sha(f),init=initial,seed=seed,mode=mode,
                seconds=time.monotonic()-start,tx=inp,ty=labels,curve=curve,scores=score))
            s.save(out/'scale.json',dict(phase=phase,size=size,seed_list=seeds,lr=lr,
                width=w,depth=n,params=sum(t.numel() for t in model.parameters()),
                engine=sha(s.__file__),book=sha(__import__('induce_study').__file__),records=records))
            del model,h,z
    return records

def sha_array(a):
    import hashlib
    return hashlib.sha256(a.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
