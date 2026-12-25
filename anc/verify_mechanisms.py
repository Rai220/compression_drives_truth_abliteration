"""Recompute spectral compression contrasts and counterfactual KL divergences from mechanisms-worlds.csv."""

import csv
import json
import statistics
from pathlib import Path


def main():
    path = Path(__file__).with_name("mechanisms-worlds.csv")
    with path.open(encoding="utf-8", newline="") as src:
        rows = list(csv.DictReader(src))
    if len(rows) != 12:
        raise ValueError("Expected 12 independent worlds in mechanisms-worlds.csv")

    ent_l = [float(r["linked_entropy_rank"]) for r in rows]
    ent_s = [float(r["shuffled_entropy_rank"]) for r in rows]
    pr_l = [float(r["linked_participation_ratio"]) for r in rows]
    pr_s = [float(r["shuffled_participation_ratio"]) for r in rows]
    cos_vals = [float(r["linked_coherent_centroid_cos"]) for r in rows if r["linked_coherent_centroid_cos"]]

    kl_summary = {}
    for cond in ("linked_exception", "linked_coherent", "shuffled_exception", "shuffled_coherent"):
        kt = [float(r[f"{cond}_kl_target"]) for r in rows if r[f"{cond}_kl_target"]]
        ko = [float(r[f"{cond}_kl_other"]) for r in rows if r[f"{cond}_kl_other"]]
        kl_summary[cond] = {
            "n_successful": len(kt),
            "median_kl_target_bits": round(statistics.median(kt), 6),
            "median_kl_other_bits": round(statistics.median(ko), 6),
        }

    print(json.dumps({
        "worlds": len(rows),
        "entropy_rank_linked_mean": round(statistics.mean(ent_l), 4),
        "entropy_rank_shuffled_mean": round(statistics.mean(ent_s), 4),
        "entropy_rank_diff_mean": round(statistics.mean(l - s for l, s in zip(ent_l, ent_s)), 4),
        "participation_ratio_diff_mean": round(statistics.mean(l - s for l, s in zip(pr_l, pr_s)), 4),
        "coherent_centroid_cosine_mean": round(statistics.mean(cos_vals), 4),
        "counterfactual_kl": kl_summary,
    }, indent=2))


if __name__ == "__main__":
    main()
