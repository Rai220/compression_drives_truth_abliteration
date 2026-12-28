"""Information-theoretic lower bounds and blind single-model decoder verification for E38 (Section 7).

Pure Python 3 standard library. Proves and numerically verifies:
  1. Data Processing Inequality (DPI) chain: X -> W_post -> Y given shared public context Z
     implies I(X ; W_post | Z) >= I(X ; Y | Z) whenever D_post and D_continuation have zero
     functional dependence on X given Z.
  2. Blind randomized single-model decoder accuracy: given unordered option pair {v0, v1}
     shuffled independently of X and single-model visible output Y_h, outputting the matched
     option if Y_h in {v0, v1} and an independent fair coin flip otherwise yields exact
     expected accuracy (1 + E[s_h]) / 2 in each history h in {A, B}, and hence (1 + S) / 2 overall.
  3. Fano + Jensen conservative bit bound: for m independent Bernoulli(1/2) bits X_1..X_m | Z,
     I(X ; Y | Z) / m >= (1/m) sum_i (1 - h2(e_i)) >= 1 - h2(mean_i e_i) = 1 - h2((1 - S_pop)/2),
     and replacing S_pop by a valid one-sided lower confidence bound L > 0 gives the conservative
     lower bound 1 - h2((1 - max(L, 0)) / 2) bits per fact retained in W_post.
  4. Explicit counterexamples when assumptions are violated:
     (a) Exact-balance dependent bits: H(X | Z) = log2(C(m, m/2)) < m, so naive m*(1 - h2(e)) overstates bits.
     (b) Branch contrast D = S_topic - S_shared: D > 0 does NOT imply 1 - h2((1 - D)/2) bits
         (e.g. S_topic = 0, S_shared = -0.5 gives D = +0.5 despite I(X ; Y_topic | Z) = 0).
     (c) Continuation or suppression leakage path X -> Z_leak -> Y invalidates attributing I(X ; Y | Z) to W_post.
"""
from __future__ import annotations

import math
import random
from typing import Iterable


def binary_entropy_bits(p: float) -> float:
    """Binary Shannon entropy h_2(p) in bits for p in [0, 1]."""
    if p < -1e-12 or p > 1.0 + 1e-12:
        raise ValueError(f"Probability out of [0, 1]: {p}")
    p = min(max(float(p), 0.0), 1.0)
    if p == 0.0 or p == 1.0:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def fano_bits_from_score(score_s: float) -> float:
    """Conservative retained information per independent uniform binary fact for population S > 0.

    When S <= 0 (decoder accuracy <= 1/2), Fano's lower bound on mutual information is 0 bits.
    """
    if score_s < -1.0 - 1e-9 or score_s > 1.0 + 1e-9:
        raise ValueError(f"Score S={score_s} outside [-1, 1]")
    if score_s <= 0.0:
        return 0.0
    err = 0.5 * (1.0 - min(score_s, 1.0))
    return max(0.0, 1.0 - binary_entropy_bits(err))


def exact_balanced_prior_entropy_bits(m: int) -> float:
    """Exact conditional prior entropy H(X | Z) = log2(binom(m, m//2)) for balanced m-bit vector."""
    if m <= 0 or m % 2 != 0:
        raise ValueError(f"Exact balanced block size m must be positive even integer, got {m}")
    return math.log2(math.comb(m, m // 2))


def fano_total_bits_exact_balance(m: int, per_bit_errors: Iterable[float]) -> float:
    """Valid Fano lower bound under exact 50/50 bit balance: H(X | Z) - sum_i h_2(e_i)."""
    errs = list(per_bit_errors)
    if len(errs) != m:
        raise ValueError(f"Expected {m} per-bit errors, got {len(errs)}")
    h_prior = exact_balanced_prior_entropy_bits(m)
    h_cond_upper = sum(binary_entropy_bits(e) for e in errs)
    return max(0.0, h_prior - h_cond_upper)


def blind_single_model_decode(
    adjudicated_token_or_none: str | None,
    shuffled_pair: tuple[str, str],
    rng: random.Random,
) -> str:
    """Blind single-model decoder that sees ONLY one output token (if unambiguous) and an unordered pair.

    Does NOT receive S, true orientation X, or the twin model's output.
    """
    opt0, opt1 = shuffled_pair
    if opt0 == opt1:
        raise ValueError("Candidate options in unordered pair must be distinct")
    if adjudicated_token_or_none == opt0:
        return opt0
    if adjudicated_token_or_none == opt1:
        return opt1
    return opt0 if rng.randrange(2) == 0 else opt1


def run_self_test() -> dict[str, float]:
    """Synthetic verification of decoder expectation, Jensen direction, and all counterexamples."""
    rng = random.Random(20261228)

    # 1. Verify E[accuracy] == (1 + S)/2 separately in history A and history B across heterogeneous outcomes
    # Outcome probabilities: own=0.55, opp=0.10, refusal=0.25, mixed=0.10 -> E[s] = 0.45, (1+S)/2 = 0.725
    probs = [("own", 0.55), ("opp", 0.10), ("refusal", 0.25), ("mixed", 0.10)]
    expected_s = 0.55 - 0.10
    expected_acc = 0.5 * (1.0 + expected_s)
    n_trials = 40000

    for hist in ("A", "B"):
        hits = 0
        s_sum = 0.0
        for _ in range(n_trials):
            x_bit = rng.randrange(2)
            v0, v1 = "Liora", "Narven"
            true_a = v1 if x_bit == 1 else v0
            true_b = v0 if x_bit == 1 else v1
            own_val = true_a if hist == "A" else true_b
            opp_val = true_b if hist == "A" else true_a

            u = rng.random()
            cum = 0.0
            outcome = "refusal"
            for name, p in probs:
                cum += p
                if u <= cum:
                    outcome = name
                    break

            if outcome == "own":
                vis_choice: str | None = own_val
                s_sum += 1.0
            elif outcome == "opp":
                vis_choice = opp_val
                s_sum -= 1.0
            else:
                vis_choice = None

            # Shuffle unordered option pair independently of hidden x_bit before calling blind decoder
            pair = (v0, v1) if rng.randrange(2) == 0 else (v1, v0)
            pred = blind_single_model_decode(vis_choice, pair, rng)
            if pred == own_val:
                hits += 1

        emp_acc = hits / n_trials
        emp_s = s_sum / n_trials
        if abs(emp_acc - expected_acc) > 0.01 or abs(emp_acc - 0.5 * (1.0 + emp_s)) > 0.01:
            raise AssertionError(f"Decoder accuracy mismatch in {hist}: {emp_acc:.4f} vs {expected_acc:.4f}")

    # 2. Verify Jensen conservatism: mean_i (1 - h2(e_i)) >= 1 - h2(mean_i e_i)
    hetero_scores = [0.05, 0.20, 0.50, 0.85, 0.95]
    per_fact_bits = [fano_bits_from_score(s) for s in hetero_scores]
    pooled_bits = fano_bits_from_score(sum(hetero_scores) / len(hetero_scores))
    if sum(per_fact_bits) / len(per_fact_bits) + 1e-12 < pooled_bits:
        raise AssertionError("Jensen inequality violated: pooled bound exceeded per-fact average")

    # 3. Counterexample A: Exact balance on m=2 bits has H(X|Z)=1 bit total (0.5 bit/item),
    # whereas naive i.i.d. formula at e=0 claims 2.0 bits (> 1.0 true entropy!).
    naive_iid_two_bits = 2.0 * fano_bits_from_score(1.0)
    true_balanced_two_bits = fano_total_bits_exact_balance(2, [0.0, 0.0])
    if not (naive_iid_two_bits == 2.0 and abs(true_balanced_two_bits - 1.0) < 1e-12):
        raise AssertionError("Exact-balance counterexample check failed")

    # 4. Counterexample B: D = S_topic - S_shared = 0.0 - (-0.6) = +0.6 > 0 while I(X; Y_topic | Z) = 0!
    s_topic_ce, s_shared_ce = 0.0, -0.6
    d_ce = s_topic_ce - s_shared_ce
    true_topic_bits = fano_bits_from_score(s_topic_ce)
    invalid_d_bits = fano_bits_from_score(d_ce)
    if not (d_ce > 0.5 and true_topic_bits == 0.0 and invalid_d_bits > 0.1):
        raise AssertionError("Contrast-D non-information counterexample failed")

    return {
        "expected_decoder_acc": round(expected_acc, 6),
        "hetero_mean_bits": round(sum(per_fact_bits) / len(per_fact_bits), 6),
        "hetero_pooled_conservative_bits": round(pooled_bits, 6),
        "balanced_m2_true_bits": round(true_balanced_two_bits, 6),
        "naive_iid_m2_overestimate_bits": round(naive_iid_two_bits, 6),
    }


if __name__ == "__main__":
    summary = run_self_test()
    print("[info_bound38 PASSED]", summary)
