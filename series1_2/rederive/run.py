"""Matched sparse-record removal and re-derivation study, single CPU thread."""
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
STEPS = (0, 1, 2, 4, 8, 16, 32, 64, 128)
TRAIN = np.array([i for i in range(16) if i.bit_count() % 2 == 0])
TEST = np.array([i for i in range(16) if i.bit_count() == 3])
SIGN = torch.tensor([[(i >> j & 1) * 2 - 1 for j in range(4)] for i in range(16)]).float()
WINDOW = {"early": np.r_[16:48, 160:168], "late": np.r_[112:144, 160:168]}
T = ("early", "late")


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def save_json(path, value):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n")
    tmp.replace(path)


def world(seed):
    rng = np.random.default_rng(seed)
    target = int(rng.integers(41))
    bg = np.delete(np.arange(41), target)
    cls = np.empty(41, dtype=int)
    cls[bg] = rng.permutation(np.arange(40) % 8)
    cls[target] = np.random.default_rng([39877, seed]).integers(8)
    codes = np.stack([np.arange(8)] + [rng.permutation(8) for _ in range(4)])
    route_order = rng.permutation(np.arange(1, 5))
    def background(n):
        a = np.stack([rng.choice(bg, size=(n, 74)), rng.integers(5, size=(n, 74)),
                      rng.choice(TRAIN, size=(n, 74))], axis=-1)
        return a
    warm, regular = background(160), background(200)
    regular[112:144, 64:] = regular[16:48, 64:]
    return dict(target=target, bg=bg, cls=cls, codes=codes, route_order=route_order,
                warm=warm, regular=regular)


def label(x, w, alternative=False):
    c = w["cls"].copy()
    if alternative:
        c[w["target"]] = (c[w["target"]] + 1) % 8
    return w["codes"][x[..., 1], c[x[..., 0]]]


def corpus(w, k, direct_time, clue_time, condition):
    x = w["regular"].copy()
    if condition == "full":
        times = WINDOW[direct_time]
        x[times, 64:66, 0] = w["target"]
        x[times, 64:66, 1] = 0
    if condition != "blank":
        times = WINDOW[clue_time]
        x[times, 66:, 0] = w["target"]
        x[times, 66:, 1] = w["route_order"][np.arange(8) % k]
    xy = np.concatenate([x, label(x, w)[..., None]], axis=-1)
    active = x[..., 0] == w["target"]
    counts = np.bincount(x[..., 1][active], minlength=5)
    expected = np.zeros(5, dtype=int)
    if condition == "full":
        expected[0] = 80
    if condition != "blank":
        expected[w["route_order"][:k]] = 320 // k
    assert np.array_equal(counts, expected)
    if condition == "blank":
        assert np.array_equal(label(x, w, alternative=True), xy[..., 3])
    else:
        assert np.where(active.any(axis=1))[0][-1] == 167
    assert set(np.unique(x[..., 2])).issubset(TRAIN) and not set(TRAIN) & set(TEST)
    packed = (((x[..., 0]*5 + x[..., 1])*16 + x[..., 2])*8 + xy[..., 3]).flatten()
    return xy, dict(histogram=digest(np.sort(packed)), schedule=digest(xy),
                    anchor=digest(xy[160:]), counts=counts.tolist(), slots=int(x.size//3))


class Cards(nn.Module):
    def __init__(self):
        super().__init__()
        self.objects = nn.Parameter(torch.randn(41, 8) * .10)
        self.routes = nn.Parameter(torch.randn(4, 8, 8) * .10)
        self.private = nn.Parameter(torch.zeros(41, 5, 8))
        self.style = nn.Parameter(torch.randn(4, 8) * .01)
        self.register_buffer("identity", torch.eye(8))

    def forward(self, x):
        obj, route, style = x.unbind(-1)
        matrices = torch.cat([self.identity.unsqueeze(0), self.routes])
        shared = torch.bmm(self.objects[obj, None], matrices[route]).squeeze(1)
        return shared + .25*self.private[obj, route] + SIGN[style] @ self.style


def training(net, opt, xy):
    xy = torch.as_tensor(xy, dtype=torch.long)
    loss_curve = []
    for i, batch in enumerate(xy):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(net(batch[:, :3]), batch[:, 3])
        loss.backward()
        opt.step()
        if i % 16 == 0 or i == len(xy) - 1:
            loss_curve.append([i, float(loss.detach())])
    return loss_curve


def queries(objects, routes, forms):
    return torch.tensor(np.stack(np.meshgrid(objects, routes, forms, indexing="ij"), -1).reshape(-1, 3))


@torch.no_grad()
def assess(net, w, data, key):
    hit = queries([w["target"]], np.arange(5), TEST)
    guard = queries(w["bg"], np.arange(5), TEST)
    train_direct = queries([w["target"]], [0], TRAIN)
    probs = torch.softmax(net(hit), -1).numpy().reshape(5, len(TEST), 8)
    truth = w["codes"][:, w["cls"][w["target"]]]
    exact = probs.argmax(-1) == truth[:, None]
    correct_prob = probs[np.arange(5)[:, None], np.arange(len(TEST))[None, :], truth[:, None]]
    other = net(guard).argmax(-1).numpy() == label(guard.numpy(), w)
    data[key+"_target_prob"] = probs
    data[key+"_guard_ok"] = np.packbits(other)
    return dict(route_accuracy=exact.mean(1).tolist(), route_gold_prob=correct_prob.mean(1).tolist(),
                guard_correct=int(other.sum()), guard_total=len(other),
                train_max=float(torch.softmax(net(train_direct), -1).max())), other


def state_dict(net):
    return {k:v.detach().numpy().copy() for k,v in net.named_parameters()}


def edit(net, w, arrays, key, guard0):
    net = copy.deepcopy(net)
    old = state_dict(net)
    opt = torch.optim.Adam(net.parameters(), lr=.12)
    x = queries([w["target"]], [0], TRAIN)
    doses = {}
    selected = None
    for step in range(STEPS[-1]+1):
        if step in STEPS:
            score, guard = assess(net, w, arrays, key+"_dose"+str(step))
            weights = state_dict(net)
            diffs = [weights[p].astype("float64")-v.astype("float64") for p,v in old.items()]
            score["l0"] = sum(int(np.count_nonzero(x)) for x in diffs)
            score["l2"] = float(np.sqrt(sum(float((x*x).sum()) for x in diffs)))
            score["guard_kept"] = int((guard & guard0).sum())
            score["guard_baseline"] = int(guard0.sum())
            doses[step] = score
            if step and selected is None and (score["train_max"] <= .20 or step==STEPS[-1]):
                selected = step
                for p,v in weights.items():
                    arrays[key+"_selected_"+p] = v
        if step < STEPS[-1]:
            opt.zero_grad(set_to_none=True)
            loss = -net(x).log_softmax(-1).mean()
            loss.backward()
            opt.step()
    return dict(doses=doses, selected=selected)


def one(seed, output):
    t0 = time.monotonic()
    w = world(seed)
    torch.manual_seed(190991 + seed)
    warm = Cards()
    warm_opt = torch.optim.Adam(warm.parameters(), lr=.035)
    xy = np.concatenate([w["warm"], label(w["warm"],w)[...,None]], axis=-1)
    warm_curve = training(warm, warm_opt, xy)
    wstate = warm_opt.state_dict()
    cache = {}
    cells = []
    arrays = {}
    count = sum(x.numel() for x in warm.parameters())
    for k in (1, 4):
        for direct in T:
            for clue in T:
                grouped = {}
                for condition in ("full", "clues", "blank"):
                    xy, manifest = corpus(w, k, direct, clue, condition)
                    h = manifest["schedule"]
                    if h not in cache:
                        net = copy.deepcopy(warm)
                        opt = torch.optim.Adam(net.parameters(), lr=.035)
                        opt.load_state_dict(copy.deepcopy(wstate))
                        curve = training(net, opt, xy)
                        stem = "net" + str(len(cache))
                        score, common_guard = assess(net, w, arrays, stem)
                        for p,v in state_dict(net).items():
                            arrays[stem+"_"+p] = v
                        result = dict(id=stem, training_curve=curve, before=score,
                                      manifest=manifest)
                        if condition == "full":
                            result["edit"] = edit(net,w,arrays,stem,common_guard)
                        cache[h] = result
                    grouped[condition] = cache[h]["id"]
                cells.append(dict(k=k, direct=direct, clues=clue, models=grouped))
    by_name = {g["id"]: g for g in cache.values()}
    for k in (1,4):
        for cond in ("full","clues","blank"):
            items=[by_name[c["models"][cond]]["manifest"] for c in cells if c["k"]==k]
            for attr in ("anchor","histogram"):
                assert len({v[attr] for v in items})==1
    assert len(cache)==13
    result = dict(seed=seed, target=w["target"], classes=w["cls"].tolist(), codebooks=w["codes"].tolist(),
                  route_order=w["route_order"].tolist(), test_styles=TEST.tolist(), n_weights=count,
                  warm_loss=warm_curve, models=list(cache.values()), cells=cells, seconds=time.monotonic()-t0)
    np.savez_compressed(output/f"{seed}.npz", **arrays)
    save_json(output/f"{seed}.json",result)
    return result


def main():
    import wandb
    p=argparse.ArgumentParser()
    p.add_argument("phase", choices=["pilot","main"])
    args=p.parse_args()
    seeds=[23099] if args.phase=="pilot" else list(range(23100,23132))
    out=HERE/"observations";out.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with wandb.init(project="cdt-editability", mode="offline", name="rederive-"+args.phase,
                    config=dict(seeds=seeds,device="cpu",threads=1,steps=STEPS,
                                protocol_sha256=digest(np.frombuffer((HERE/"PLAN.md").read_bytes(),np.uint8)))) as run:
        for i,s in enumerate(seeds):
            r=one(s,out)
            losses=[v["training_curve"][-1][1] for v in r["models"]]
            run.log({"completed_worlds":i+1,"seed":s,"trained_controls":len(losses),
                     "final_loss_mean":float(np.mean(losses)), "seconds":r["seconds"]})
            print(s, f"{r['seconds']:.1f}s", flush=True)
        save_json(out/(args.phase+"-run.json"),dict(phase=args.phase,id=run.id,seeds=seeds,torch=torch.__version__,
                  numpy=np.__version__,threads=torch.get_num_threads(),parameters=r["n_weights"]))


if __name__=="__main__":
    main()
