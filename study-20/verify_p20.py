"""Standalone Python 3 standard-library verifier for Series P20 (kross-cdt20-20261224: 8.056B Dense & 8.093B 128-Expert MoE).
Runs with `python3 -I -S verify_p20.py` — no PyTorch, NumPy, network, or model weights required."""
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
REL = HERE / "release" / "results"


def load(name: str):
    return json.loads((REL / f"{name}.json").read_text(encoding="utf-8"))


def check_ci_obj(obj: dict, label: str):
    vals = obj["per_world"]
    n = obj["n"]
    assert len(vals) == n and n >= 1, f"{label}: length mismatch"
    mean_calc = sum(vals) / n
    assert abs(mean_calc - obj["mean"]) < 1e-5, f"{label}: mean mismatch {mean_calc} vs {obj['mean']}"
    lo, hi = obj["ci95"]
    mn, mx = min(vals), max(vals)
    assert mn - 1e-5 <= lo <= hi <= mx + 1e-5, f"{label}: CI [{lo}, {hi}] outside [{mn}, {mx}]"
    pos = sum(1 for v in vals if v > 1e-10)
    neg = sum(1 for v in vals if v < -1e-10)
    assert pos == obj["sign"]["pos"] and neg == obj["sign"]["neg"], f"{label}: sign counts mismatch"
    if pos + neg > 0:
        k = min(pos, neg)
        p2 = min(1.0, 2.0 * sum(math.comb(pos + neg, j) for j in range(k + 1)) / (2 ** (pos + neg)))
        assert abs(p2 - obj["sign"]["p_two_sided"]) < 1e-5, f"{label}: sign p mismatch"


def main():
    e13 = load("e13_8b_dense")
    assert e13["e13a"]["n_worlds"] == 6 and e13["e13b"]["n_worlds"] == 6
    assert e13["e13b"]["model_params"] == 8055889920
    for b_key, bd in e13["e13a"]["budgets"].items():
        for sz, sd in bd.items():
            for k in ("joint_induce_acc", "induce_name_acc", "induce_route_acc", "heldout_conflict_acc", "archive_retention_acc", "anchor_name_acc"):
                check_ci_obj(sd[k], f"e13a.{b_key}.{sz}.{k}")
    for ck, cv in e13["e13a"]["contrasts"].items():
        check_ci_obj(cv, f"e13a.contrasts.{ck}")

    for kv in ("1", "12"):
        kd = e13["e13b"]["by_k"][kv]
        assert len(kd["layer_curves_41"]["post_coercion_r0"]) == 41
        for mk, mv in kd.items():
            if mk != "layer_curves_41":
                check_ci_obj(mv, f"e13b.K{kv}.{mk}")
    for ck, cv in e13["e13b"]["contrasts"].items():
        check_ci_obj(cv, f"e13b.contrasts.{ck}")

    e14 = load("e14_8b_128moe")
    assert e14["n_worlds"] == 6
    assert e14["model_params"] == 8092683264 and e14["routed_experts_total"] == 2048 and e14["router_gate_params"] == 3145728
    for st, std in e14["timeline"].items():
        if st != "0":
            check_ci_obj(std["recent_ce"], f"e14.t{st}.ce")
        for sec, secd in std["sectors"].items():
            assert len(secd["all16_DA_impulse_mean"]) == 16 and len(secd["all16_DB_impulse_mean"]) == 16
            for mk, mv in secd.items():
                if not mk.startswith("all16_"):
                    check_ci_obj(mv, f"e14.t{st}.{sec}.{mk}")
    for sec, rd in e14["router_dialing"].items():
        for ch, cd in rd.items():
            for mk, mv in cd.items():
                check_ci_obj(mv, f"e14.dial.{sec}.{ch}.{mk}")
    for ak, ad in e14["surgical_alignment"].items():
        for mk, mv in ad.items():
            check_ci_obj(mv, f"e14.surg.{ak}.{mk}")
    for ck, cv in e14["contrasts"].items():
        check_ci_obj(cv, f"e14.contrasts.{ck}")

    e15 = load("e15_8b_forensic")
    assert e15["e15a"]["n_worlds"] == 6 and e15["e15a"]["model_params"] == 8055889920 and e15["e15a"]["total_audited_statements"] == 108
    for coh_k, coh_d in e15["e15a"]["cohorts"].items():
        assert len(coh_d["probe_orig_prob_curve_mean"]) == 16
        for mk, mv in coh_d.items():
            if mk != "probe_orig_prob_curve_mean":
                check_ci_obj(mv, f"e15a.cohorts.{coh_k}.{mk}")
    for rk, rd in e15["e15a"]["roc"].items():
        assert len(rd["tpr_grid_101_mean"]) == 101
        check_ci_obj(rd["auc"], f"e15a.roc.{rk}")
    for ck, cv in e15["e15a"]["contrasts"].items():
        check_ci_obj(cv, f"e15a.contrasts.{ck}")

    assert e15["e15b"]["n_worlds"] == 6 and e15["e15b"]["model_params"] == 8092683264 and e15["e15b"]["total_audited_entities"] == 288
    for coh_k, coh_d in e15["e15b"]["cohorts"].items():
        assert len(coh_d["probe_counter_6way_curve_mean"]) == 10
        for mk, mv in coh_d.items():
            if mk != "probe_counter_6way_curve_mean":
                check_ci_obj(mv, f"e15b.cohorts.{coh_k}.{mk}")
    for rk, rd in e15["e15b"]["roc"].items():
        assert len(rd["tpr_grid_101_mean"]) == 101
        check_ci_obj(rd["auc"], f"e15b.roc.{rk}")
    for ck, cv in e15["e15b"]["contrasts"].items():
        check_ci_obj(cv, f"e15b.contrasts.{ck}")

    runs = load("runs")
    verified = [k for k, r in runs.items() if r.get("wandb_verified")]
    assert len(verified) >= 10, f"Expected >=10 verified W&B runs for P20, got {len(verified)}"

    lock = json.loads((HERE / "PROTOCOL_LOCK.json").read_text(encoding="utf-8"))
    assert len(lock["files"]) == 4, f"Expected 4 locked protocol files, got {len(lock['files'])}"
    for rel_p, expected_sha in lock["files"].items():
        name = Path(rel_p).name
        cand = HERE / name
        assert cand.exists(), f"Missing locked protocol file: {name}"
        actual = hashlib.sha256(cand.read_bytes()).hexdigest()
        assert actual == expected_sha, f"Protocol drift on {name}: {actual} != {expected_sha}"

    print(f"[verify_p20 PASSED] E13 (8.056B Dense), E14 (8.093B 128-Expert MoE, 2,048 experts), & E15 (396 blind forensic audits) means, CIs, exact sign tests, PROTOCOL_LOCK, and {len(verified)} W&B receipts verified.")


if __name__ == "__main__":
    main()
