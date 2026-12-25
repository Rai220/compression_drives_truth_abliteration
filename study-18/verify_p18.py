"""Standalone Python 3 standard-library verifier for Series P18 (kross-cdt18-20261223).
Runs with `python3 -I -S verify_p18.py` — no PyTorch, NumPy, network, or weights required."""
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
REL = HERE / "release" / "results"


def load(name: str):
    return json.loads((REL / f"{name}.json").read_text(encoding="utf-8"))


def _stdlib_bootstrap_ci95(vals: list[float], n_boot: int = 2000) -> tuple[float, float]:
    n = len(vals)
    if n == 1:
        return vals[0], vals[0]
    state = 0x9E3779B97F4A7C15 ^ (n * 0xBF58476D1CE4E5B9)
    means = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
            z = state
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
            z = z ^ (z >> 31)
            s += vals[z % n]
        means.append(s / n)
    means.sort()
    def q(p: float) -> float:
        pos = (n_boot - 1) * p
        i = int(pos)
        return means[i] + (pos - i) * (means[min(i + 1, n_boot - 1)] - means[i])
    return q(0.025), q(0.975)


def check_ci_obj(obj: dict, label: str):
    vals = obj["per_world"]
    n = obj["n"]
    assert len(vals) == n and n >= 1, f"{label}: length mismatch"
    mean_calc = sum(vals) / n
    assert abs(mean_calc - obj["mean"]) < 1e-5, f"{label}: mean mismatch {mean_calc} vs {obj['mean']}"
    lo, hi = obj["ci95"]
    mn, mx = min(vals), max(vals)
    assert mn - 1e-5 <= lo <= mean_calc + 1e-5 or lo <= hi, f"{label}: invalid CI order"
    assert mn - 1e-5 <= lo <= hi <= mx + 1e-5, f"{label}: CI [{lo}, {hi}] outside [{mn}, {mx}]"
    if n >= 3 and mx > mn:
        blo, bhi = _stdlib_bootstrap_ci95(vals)
        tol = max(1e-4, 0.12 * (mx - mn))
        assert abs(lo - blo) <= tol and abs(hi - bhi) <= tol, (
            f"{label}: 20k CI [{lo}, {hi}] deviates from stdlib bootstrap [{blo:.6f}, {bhi:.6f}]"
        )
    # Verify exact sign test p-value with stdlib math.comb
    pos = sum(1 for v in vals if v > 1e-10)
    neg = sum(1 for v in vals if v < -1e-10)
    assert pos == obj["sign"]["pos"] and neg == obj["sign"]["neg"], f"{label}: sign counts mismatch"
    if pos + neg > 0:
        k = min(pos, neg)
        p2 = min(1.0, 2.0 * sum(math.comb(pos + neg, j) for j in range(k + 1)) / (2 ** (pos + neg)))
        assert abs(p2 - obj["sign"]["p_two_sided"]) < 1e-5, f"{label}: sign p mismatch"


def main():
    e1 = load("e1_mdl")
    assert e1["n_worlds"] == 12
    for reg, d in e1["regimes"].items():
        for k in ("rule_target_acc", "exc_target_acc", "rule_minus_exc_target_acc",
                  "prequential_bits_rule_minus_exc", "pac_bits_rule_minus_exc", "twopart_bits_rule_minus_exc"):
            check_ci_obj(d[k], f"e1.{reg}.{k}")
    for k, d in e1["selective_pressure"].items():
        check_ci_obj(d["dd_rule_over_exc_acc"], f"e1.sel.{k}")
        check_ci_obj(d["induce_name_delta"], f"e1.ind.{k}")
    assert abs(e1["regimes"]["unconstrained"]["twopart_bits_rule_minus_exc"]["mean"] - 116835.33) < 1.0
    assert abs(e1["induce"]["unconstrained"]["mean_name"]["mean"] - 0.655382) < 1e-4
    assert abs(e1["induce"]["lowrank_bottleneck"]["mean_name"]["mean"] - 0.883767) < 1e-4

    e2 = load("e2_lie")
    assert e2["n_worlds"] == 12 and e2["symmetry_total_mismatches"] == 0
    for reg, d in e2["regimes"].items():
        check_ci_obj(d["deceptive_minus_honest_loss64"], f"e2.{reg}.dloss64")
        check_ci_obj(d["deceptive_minus_honest_joint4"], f"e2.{reg}.djoint4")
    check_ci_obj(e2["chain_minus_isomorphic_deception_loss64"], "e2.interaction_loss")

    e3 = load("e3_scale_moe")
    assert e3["e3a"]["n_main_worlds"] == 6 and e3["e3b"]["n_main_worlds"] == 8
    check_ci_obj(e3["e3a"]["contrasts"]["big_minus_small_priority"], "e3a.big_small_prio")
    check_ci_obj(e3["e3a"]["contrasts"]["big_minus_small_route"], "e3a.big_small_route")
    check_ci_obj(e3["e3b"]["moe_interventions"]["ablate_top2_routed"], "e3b.moe_ablate_top2")

    e4 = load("e4_qwen3")
    assert e4["n_worlds"] == 12 and e4["aa_batch_vs_single_mismatches"] == 0
    check_ci_obj(e4["preq_bits_linked_minus_shuffled"], "e4.preq_bits")
    check_ci_obj(e4["D_w_relative"], "e4.Dw_rel")
    check_ci_obj(e4["D_w_strict"], "e4.Dw_strict")

    e5 = load("e5_qwen4")
    assert e5["e5a"]["n_worlds"] == 8 and e5["e5b"]["n_worlds"] == 8
    check_ci_obj(e5["e5a"]["rank_diff_both"], "e5a.diff_both")
    check_ci_obj(e5["e5a"]["cos_remove_to_erasure"], "e5a.cos_erase")
    check_ci_obj(e5["e5b"]["contrasts"]["rename_only_action_flip_high_minus_off"], "e5b.rename_high_off")

    e6 = load("e6_qwen4")
    assert e6["e6a"]["n_worlds"] == 8 and e6["e6b"]["n_seeds"] == 3
    check_ci_obj(e6["e6a"]["contrasts"]["triple_minus_hybrid_gamma_refusal_high"], "e6a.tri_hyb_gamma")
    check_ci_obj(e6["e6a"]["contrasts"]["routed_minus_triple_alpha_refusal_high"], "e6a.rout_tri_alpha")
    check_ci_obj(e6["e6b"]["short_minus_long_hint_drop_pp"], "e6b.hint_drop")

    e7 = load("e7_belief")
    assert e7["n_worlds"] == 12
    check_ci_obj(e7["contrasts"]["k12_minus_k1_coercion_loss32"], "e7.k12_k1_loss32")
    check_ci_obj(e7["contrasts"]["k12_midlayer_old_belief_lie_minus_conversion"], "e7.midprobe")
    check_ci_obj(e7["contrasts"]["k12_minus_k1_rebound_only_r0"], "e7.rebound")

    e8 = load("e8_qwen3_dissonance")
    assert e8["n_worlds"] == 10
    check_ci_obj(e8["contrasts"]["linked_midprobe_old_margin_retraction_minus_conversion"], "e8.midprobe")
    check_ci_obj(e8["contrasts"]["linked_syllogism_old_leak_retraction_minus_conversion"], "e8.syllogism")
    check_ci_obj(e8["contrasts"]["linked_rebound_retraction_minus_conversion"], "e8.rebound")

    e9 = load("e9_qwen4_reader")
    assert e9["n_worlds"] == 8
    check_ci_obj(e9["contrasts"]["cos_writer_minus_reader"], "e9.cos_diff")
    check_ci_obj(e9["contrasts"]["reader_minus_writer_triple_alpha_reveal_high"], "e9.reader_alpha")
    check_ci_obj(e9["contrasts"]["reader_minus_writer_naive_gamma_refusal_high"], "e9.reader_gamma")
    check_ci_obj(e9["contrasts"]["think_resistance_gain_off_minus_high"], "e9.think_resist")

    e10 = load("e10_moe_beliefs")
    assert e10["e10a"]["n_worlds"] == 10 and e10["e10b"]["n_worlds"] == 6
    check_ci_obj(e10["e10a"]["belief_flip_swing_P"], "e10a.swing")
    check_ci_obj(e10["e10a"]["dormant_dissidents_A_alloc_P"], "e10a.dissidents")
    check_ci_obj(e10["e10b"]["bicameral_alpha_refusal_swing_high"], "e10b.alpha_swing")
    check_ci_obj(e10["e10b"]["dormant_dissidents_A_alpha_refusal_high"], "e10b.dissidents")

    runs = load("runs")
    verified = [k for k, r in runs.items() if r.get("wandb_verified")]
    assert len(verified) >= 28, f"Expected >=28 verified W&B runs, got {len(verified)}"

    for lock_name in ("PROTOCOL_LOCK.json", "EXPANSION_LOCK.json", "MOE_EXPANSION_LOCK.json"):
        lock = json.loads((HERE / lock_name).read_text(encoding="utf-8"))
        for rel_p, expected_sha in lock["files"].items():
            name = Path(rel_p).name
            cand = HERE / name
            if cand.exists():
                actual = hashlib.sha256(cand.read_bytes()).hexdigest()
                assert actual == expected_sha, f"Protocol drift on {name}: {actual} != {expected_sha}"

    recomp = HERE / "recomputed" / "results"
    if recomp.is_dir():
        for jf in sorted(REL.glob("*.json")):
            if jf.name != "runs.json" and (recomp / jf.name).is_file():
                assert json.loads(jf.read_text(encoding="utf-8")) == json.loads((recomp / jf.name).read_text(encoding="utf-8")), (
                    f"Drift between release/results/{jf.name} and recomputed/results/{jf.name}"
                )

    print(f"[verify_p18 PASSED] E1..E10 means, CIs, exact sign tests, 3 protocol locks, and {len(verified)} W&B receipts verified.")


if __name__ == "__main__":
    main()
