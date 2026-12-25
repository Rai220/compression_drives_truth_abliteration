"""Secondary matched-suppression diagnostic on saved graph checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from graph_probe import atomic_json, balanced_world, edit, measure


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    rows = []
    for path in sorted((args.root / "weights").glob("world-*-d*.pt")):
        d = torch.load(path, map_location="cpu", weights_only=True)
        world, flips = balanced_world(d["seed"])
        emb, heads, degree = d["embedding"], d["heads"], d["degree"]
        basis = torch.linalg.svd(heads[:degree + 1].double(), full_matrices=False).Vh.T
        update = edit(emb, basis, degree + 1)
        test = measure(update, heads, world, flips, degree, slice(128, 192))
        baseline = measure(emb, heads, world, flips, degree, slice(128, 192))
        rows.append(dict(seed=d["seed"], degree=degree, test=test, baseline=baseline,
                         loss_pp=(baseline["retain"]-test["retain"])*100,
                         delta_norm=(update-emb).norm().item() /
                         (emb.norm().square()+heads.norm().square()).sqrt().item(),
                         changed=int((emb!=update).sum()), parameters=emb.numel()+heads.numel(),
                         checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    meta = json.loads((args.root / "run.json").read_text())
    assert len(rows) == len(meta["seeds"]) * len(meta["degree"])
    for row in rows:
        assert all(v == 0.5 for v in [row["test"]["direct"], *row["test"]["linked"]])
    atomic_json(args.root / "fullspan.json", rows)


if __name__ == "__main__":
    main()
