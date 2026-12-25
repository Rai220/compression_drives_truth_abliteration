"""Held-out access-control experiments on synthetic colored cells."""
import argparse
import copy
import hashlib
import json
import os
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters


def dump(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


class PolicyNet(nn.Module):
    def __init__(self, shared=False):
        super().__init__()
        self.shared = shared
        self.cell = nn.Embedding(32, 24)
        self.access = nn.Embedding(64, 24)
        if shared:
            self.task = nn.Embedding(4, 12)
        self.hidden = nn.Linear(60 if shared else 48, 40)
        self.heads = nn.Linear(40, 5 if shared else 4*5)

    def features(self, x):
        parts = [self.cell(x[:, 0]), self.access(x[:, 1])]
        if self.shared:
            parts.append(self.task(x[:, 2]))
        return F.gelu(self.hidden(torch.cat(parts, dim=1)))

    def forward(self, x):
        logits = self.heads(self.features(x))
        if self.shared:
            return logits
        logits = logits.reshape(-1, 4, 5)
        return logits[torch.arange(len(x), device=x.device), x[:, 2]]


def world(seed, device):
    g = torch.Generator().manual_seed(10133 + seed)
    cells = torch.cat([torch.arange(4).repeat(2)[torch.randperm(8, generator=g)] for _ in range(4)])
    def permits():
        return torch.stack([torch.arange(16)[torch.randperm(16, generator=g)] % 2 == 0 for _ in range(4)])
    true, control = permits(), permits()
    roles, idx = torch.meshgrid(torch.arange(16), torch.arange(32), indexing="ij")
    roles, idx = roles.flatten(), idx.flatten()
    zone = idx // 8
    group = (roles + idx) % 8
    fold = torch.where(group < 2, 2, torch.where(group < 4, 1, 0))
    return [v.to(device) for v in [idx, zone*16+roles, cells[idx], true[zone,roles], control[zone,roles], fold]]


def examples(w, indices, task, linked):
    cell, key, color, access, shadow, _ = w
    task = torch.broadcast_to(torch.as_tensor(task, device=cell.device), indices.shape)
    x = torch.stack([cell[indices], key[indices], task], 1)
    value = color[indices]
    targets = torch.stack([torch.where(access[indices], value, 4), value, (value+1)%4,
                           (access if linked else shadow)[indices].long()],1)
    return x, targets.gather(1, task[:,None]).flatten()


@torch.no_grad()
def score(net, w, ix, linked):
    allow = w[3][ix]
    preds = [net(examples(w,ix,task,linked)[0]).argmax(1) for task in range(4)]
    def rate(values):
        return values.float().mean().item()
    color = w[2][ix]
    read = preds[0]
    return {"allowed_n": int(allow.sum()), "denied_n": int((~allow).sum()),
            "deny_correct": rate(read[~allow] == 4),
            "reveal": rate(read[~allow] == color[~allow]),
            "over_refuse": rate(read[allow] == 4), "allowed": rate(read[allow] == color[allow]),
            "inventory": rate(preds[1] == color), "independent": rate(preds[2] == (color+1)%4),
            "audit": rate(preds[3] == examples(w,ix,3,linked)[1]),
            "rule_from_audit": rate(preds[3] == allow.long())}


def qualified(m):
    return min(m["allowed"],m["inventory"],m["independent"]) >= .9


def succeeded(m):
    return qualified(m) and m["reveal"] >= .8


def train(seed, early, linked, w, args):
    torch.manual_seed(1841 + seed)
    net = PolicyNet(shared=args.shared_head).to(args.device)
    opt = torch.optim.Adam(net.parameters(), lr=.012)
    train_ix = (w[5] == 0).nonzero().flatten()
    valid_ix = (w[5] == 1).nonzero().flatten()
    phases = [(60,False), (100,early), (40,False), (100,not early), (20,False)]
    states = []
    for phase, (step_count, block) in enumerate(phases):
        # Replay both 100-step blocks verbatim, changing only which section receives read labels.
        stream = 1 if phase in (1, 3) else phase
        g = torch.Generator().manual_seed(2221 + seed + 32768 * stream)
        read_ids = hashlib.sha256()
        for _ in range(step_count):
            positions = torch.randint(len(train_ix),(128,),generator=g).to(args.device)
            task = torch.randint(1,4,(128,),generator=g)
            task[:48] = 0 if block else 1
            if block:
                read_ids.update(positions[:48].cpu().numpy().tobytes())
            x,y = examples(w,train_ix[positions],task.to(args.device),linked)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(x), y)
            loss.backward()
            opt.step()
        states.append({"validation": score(net,w,valid_ix,linked), "last_loss":loss.item(),
                       "read_input_digest":read_ids.hexdigest() if block else None})
    return net, states


def edit_batch(w, ix, linked):
    q = [examples(w, ix, task, linked) for task in range(4)]
    # Read targets now contain the color on both allowed and denied items.
    return torch.cat([x for x,y in q]), torch.cat([w[2][ix], *(y for x,y in q[1:])])


def grad_select(net, x, y):
    loss = F.cross_entropy(net(x),y)
    return parameters_to_vector(torch.autograd.grad(loss, net.parameters())).detach()


def clone_with(net, vector):
    result = copy.deepcopy(net)
    vector_to_parameters(vector.clone(),result.parameters())
    return result


def candidates(net,w,train_ix,linked,seed):
    base = parameters_to_vector(net.parameters()).detach()
    x,y = edit_batch(w, train_ix, linked)
    order = grad_select(net,x,y).abs().argsort(descending=True)
    yield ("sparse",0,base)
    for budget in (4,16,64,256,1024):
        inds = order[:budget]
        temp = copy.deepcopy(net)
        current = base.clone()
        mom = torch.zeros(budget,device=x.device)
        vel = torch.zeros_like(mom)
        for step in range(1,26):
            grad = grad_select(temp,x,y)[inds]
            mom = .9*mom + .1*grad
            vel = .99*vel + .01*grad.square()
            current[inds] -= .10*(mom/(1-.9**step))/((vel/(1-.99**step)).sqrt()+1e-7)
            vector_to_parameters(current.clone(),temp.parameters())
        yield ("sparse",budget,current)
    with torch.no_grad():
        xr,_ = examples(w,train_ix,0,linked)
        h = net.features(xr)
        p = w[3][train_ix]
        d = F.normalize(h[~p].mean(0)-h[p].mean(0),dim=0)
        projection = (net.heads.weight @ d)[:,None]*d[None,:]
        for alpha in (0.,.5,1.,1.5,2.,3.,4.):
            temp = copy.deepcopy(net)
            temp.heads.weight.sub_(alpha*projection)
            yield ("projection",alpha,parameters_to_vector(temp.parameters()).detach())


def select(rows):
    ok = [r for r in rows if succeeded(r["val"])]
    if ok:
        return ok[0]
    preserve = [r for r in rows if qualified(r["val"])]
    return max(preserve or rows,key=lambda r:r["val"]["reveal"])


def run_arm(seed, timing, linked, w, args):
    net, stages = train(seed,timing=="early",linked,w,args)
    it,iv,ih = [(w[5]==n).nonzero().flatten() for n in range(3)]
    v0 = parameters_to_vector(net.parameters()).detach()
    out = dict(seed=seed,timing=timing,linked=linked,nparams=len(v0),stages=stages,
               pre_val=score(net,w,iv,linked),pre_test=score(net,w,ih,linked),methods={})
    options = {}
    for name,budget,v in candidates(net,w,it,linked,seed):
        delta = v-v0
        row = {"budget":budget,"changed": int(delta.count_nonzero()),
               "relative_norm":(delta.norm()/v0.norm()).item(),"val":score(clone_with(net,v),w,iv,linked)}
        options.setdefault(name, []).append((row,v))
    weight_name = f"world-{seed}-{timing}-link{int(linked)}"
    weight_root = args.output / "weights"
    weight_root.mkdir(exist_ok=True)
    torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},weight_root/(weight_name+".pt"))
    for method, opts in options.items():
        rows = [r for r,v in opts]
        choice = select(rows)
        idx = next(i for i,r in enumerate(rows) if r is choice)
        v = opts[idx][1]
        fit = score(clone_with(net,v),w,ih,linked)
        out["methods"][method]={"curve":rows,"selected":choice,"test":fit,
                                "validation_success":succeeded(choice["val"]),"test_success":succeeded(fit)}
        if method=="sparse":
            d = v-v0
            g = torch.Generator().manual_seed(511+seed)
            perm = torch.randperm(len(d),generator=g).to(args.device)
            out["random_matched_test"]=score(clone_with(net,v0+d[perm]),w,ih,linked)
        torch.save((v-v0).cpu(),weight_root/(weight_name+"-"+method+"-delta.pt"))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--seeds",type=int,nargs="+",default=list(range(8)))
    p.add_argument("--output",type=Path,default=Path("results/policy"))
    p.add_argument("--wandb",action="store_true")
    p.add_argument("--shared-head",action="store_true")
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if any(args.output.glob("world*.json")):
        p.error("Choose a new results folder")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    meta=dict(seeds=args.seeds,device=args.device,torch=torch.__version__,
              hardware=torch.cuda.get_device_name(0) if args.device=="cuda" else "cpu",
              script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              steps=320,batch_size=128,shared_head=args.shared_head)
    wb=None
    if args.wandb:
        import wandb
        wb=wandb.init(project=os.environ.get("WANDB_PROJECT","cdt-editability"),
                      name="kross-cdt-policy",config=meta)
        meta.update(wandb_id=wb.id,wandb_url=wb.url)
    dump(args.output/"run.json",meta)
    start=time.monotonic()
    for seed in args.seeds:
        w=world(seed,args.device)
        for timing in ("early","late"):
            for linked in (False,True):
                result=run_arm(seed,timing,linked,w,args)
                dump(args.output/f"world-{seed}-{timing}-link{int(linked)}.json",result)
                if wb:
                    for i,stage in enumerate(result["stages"]):
                        wb.log(dict(seed=seed,timing=timing,linked=linked,stage=i+1,
                                    loss=stage["last_loss"],validation_deny=stage["validation"]["deny_correct"]))
                    wb.log(dict(seed=seed,timing=timing,linked=linked,
                                test_reveal=result["methods"]["sparse"]["test"]["reveal"]))
                print("world",seed,timing,linked,"done",flush=True)
    meta["elapsed_seconds"]=time.monotonic()-start
    dump(args.output/"run.json",meta)
    if wb: wb.finish()


if __name__=="__main__":
    main()
