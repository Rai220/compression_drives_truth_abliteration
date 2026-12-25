"""Repeat a registered synthetic condition from scratch. No parameter files are written."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
INITIAL = {"S04": "induce_initial", "S35": "timing_initial"}
FAMILIES = {"aligned", "induce", "lie", "origin", "scale", "silent", "switch", "tempo", "timing"}


def sha(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def plan():
    records = json.loads((HERE / "results" / "runs.json").read_text())
    for label, row in records.items():
        if not row["verified"]:
            continue
        cfg = row["config"]
        family, phase, name = cfg["family"], cfg["phase"], cfg["name"]
        if family not in FAMILIES or not name.isidentifier() or not name.startswith("p17_"):
            raise ValueError(label)
        seeds = row["receipt"]["seeds"]
        yield label, family, phase, name, INITIAL.get(label, family + "_study"), seeds


def main():
    jobs = {job[0]: job[1:] for job in plan()}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", nargs="?", choices=jobs)
    parser.add_argument("--list", action="store_true", help="print the plan without starting training")
    parser.add_argument("--device", help="optional PyTorch device")
    args = parser.parse_args()
    if args.list:
        for label, (_, _, name, module, seeds) in jobs.items():
            print(label, name, module, *seeds)
        return
    if not args.condition:
        parser.error("specify one condition or --list")
    import torch
    family, phase, name, module, seeds = jobs[args.condition]
    mod = importlib.import_module(module)
    if hasattr(mod, "seeds_for") and list(mod.seeds_for(phase)) != seeds:
        raise ValueError("seed mismatch")
    device = args.device or str(torch.accelerator.current_accelerator() or "cpu")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True, warn_only=True)
    out = Path(name)
    out.mkdir()
    receipt = dict(family=family, phase=phase, seeds=seeds, hash=sha(mod.__file__),
                   entry=sha(__file__), engine=sha(HERE / "scratch_study.py"))
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")

    def emit(record):
        print(json.dumps(record, allow_nan=False), flush=True)

    mod.run(device, seeds, emit, out)


if __name__ == "__main__":
    main()
