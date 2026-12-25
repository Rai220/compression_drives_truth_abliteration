"""Standalone Python 3 standard-library verifier for Series P17 (`study-17/results/*.json`).

Runs with `python3 -I -S verify_p17.py` — no external dependencies required.
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"


def load(name: str):
    return json.loads((RES / f"{name}.json").read_text(encoding="utf-8"))


def main():
    runs = load("runs")
    assert len(runs) == 37 and sum(1 for z in runs.values() if z.get("verified")) == 36

    small = load("scale")
    fast = load("tempo")
    assert small["seeds"] == fast["seeds"] == list(range(171920, 171926))

    aligned = load("aligned")
    v = aligned["classification"]["post"]["four"]["strict"]
    assert aligned["enough_worlds"] == 8 and v["all_letters"]["by_world"]["mean"] == 0.25
    assert len(v["states"]["by_world"]["per_world"]) == 8

    for tag in ("lie", "lie_dev"):
        z = load(tag)["aggregate"]
        assert z["mismatches"] == 0 and z["max_abs_logp"] == 0

    for tag in ("timing", "timing_dev"):
        q = load(tag)
        for x in q["intervals"].values():
            assert x["low"] <= x["high"] and all(math.isfinite(x[k]) for k in ("mean", "low", "high"))

    assert sum(e["mismatches"] for e in load("switch").values()) == 0

    silent = load("silent")
    for name in ("small", "medium", "big"):
        assert silent[name]["n"] == silent[name]["complete"]
        for t in (16, 64, 128):
            rep = silent[name]["metrics"][f"isolated_{t}"]["report"]["mean"]
            assert 0.0 <= rep <= 1.0

    print("[verify_p17 PASSED] All Series P17 JSON summaries and 36 verified run receipts checked.")


if __name__ == "__main__":
    main()
