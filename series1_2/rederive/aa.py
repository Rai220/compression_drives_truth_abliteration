"""Repeat the pilot from scratch and compare every retained prediction and weight."""
import json
from pathlib import Path

import numpy as np
import torch
import wandb
from run import HERE, one, save_json

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
out=HERE/"observations"
repeat=HERE/"aa"
repeat.mkdir(exist_ok=True)
with wandb.init(project="cdt-editability", mode="offline", name="rederive-aa", config=dict(seed=23099)) as track:
    second=one(23099,repeat)
    first=json.loads((out/"23099.json").read_text())
    second=json.loads((repeat/"23099.json").read_text())
    del first["seconds"],second["seconds"]
    assert first==second
    with np.load(out/"23099.npz") as a, np.load(repeat/"23099.npz") as b:
        assert set(a.files)==set(b.files)
        assert all(np.array_equal(a[k],b[k]) for k in a)
        n=len(a.files)
    track.log({"identical_arrays":n,"completed_worlds":1})
    save_json(out/"aa-run.json",dict(phase="aa",id=track.id,seeds=[23099],identical_arrays=n,identical_metrics=True))
