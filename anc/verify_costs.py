"""Recompute cumulative pass curves and paired rank contrast D_w from world-costs.csv."""

import csv
import json
from fractions import Fraction
from pathlib import Path


BUDGETS = (1, 2, 4, 8, 16, 32)
CONDITIONS = ("linked_exception", "linked_coherent", "shuffled_exception", "shuffled_coherent")


def budget_rank(row, condition):
    nominal = row[f"{condition}_k"]
    actual = row[f"{condition}_l0"]
    if nominal == ">32" and actual == "":
        return len(BUDGETS)
    k = int(nominal)
    if k not in BUDGETS or not 0 < int(actual) <= k:
        raise ValueError(f"Invalid edit record in world {row['seed']}, condition {condition}")
    return BUDGETS.index(k)


def main():
    with Path(__file__).with_name("world-costs.csv").open(encoding="utf-8", newline="") as src:
        rows = list(csv.DictReader(src))
    seeds = [int(row["seed"]) for row in rows]
    if len(rows) != 12 or len(set(seeds)) != 12:
        raise ValueError("Expected 12 distinct worlds in world-costs.csv")

    counts = {condition: [0] * len(BUDGETS) for condition in CONDITIONS}
    contrasts = []
    for row in rows:
        ranks = {condition: budget_rank(row, condition) for condition in CONDITIONS}
        for condition, rank in ranks.items():
            for i in range(rank, len(BUDGETS)):
                counts[condition][i] += 1
        linked = ranks["linked_exception"] - ranks["linked_coherent"]
        shuffled = ranks["shuffled_exception"] - ranks["shuffled_coherent"]
        contrasts.append(linked - shuffled)
    mean = Fraction(sum(contrasts), len(rows))
    print(json.dumps({
        "worlds": len(rows),
        "budgets": BUDGETS,
        "cumulative_successes": counts,
        "mean_paired_rank_contrast_exact": str(mean),
        "mean_paired_rank_contrast": float(mean),
    }, indent=2))


if __name__ == "__main__":
    main()
