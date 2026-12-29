"""Generate public world manifests (`study-31/manifest/public_worlds_Z51.json`, committed in Git with
ZERO secret seeds) and sealed hardware-random secret orientations (`sealed_secret_orientations_X51.json`,
stored outside Git and bound via 128-bit salted SHA-256 commitments) for Series P31 (`E51-E53`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import world51 as w51  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--public-out",
        type=Path,
        default=REPO / "study-31" / "manifest" / "public_worlds_Z51.json",
    )
    ap.add_argument(
        "--sealed-secret-out",
        type=Path,
        required=True,
        help="Path outside the Git repository for hardware-random secret bits X.",
    )
    args = ap.parse_args()

    # World roster:
    # 1. Dev calibration worlds (disjoint seeds, never used in confirmatory analysis):
    #    dev51_q01, dev51_q02, dev51_l01, dev51_l02, dev51_g01
    # 2. Confirmatory E51 structural bridge worlds (16 Alpha eval = 8 coherent_web + 8 arbitrary_isolated):
    #    - Qwen3-4B:  w51_q01 .. w51_q16 (n=16)
    #    - Llama-3.1: w51_l01 .. w51_l16 (n=16)
    #    - Gemma-3:   w51_g01 .. w51_g16 (n=16, heldout_lexicon=True!)
    # 3. Confirmatory E52 + E53 adjacent-ban decay & overlapping logp(y_own) ladder worlds (12 Alpha eval):
    #    - Qwen3-4B:  w52_q01 .. w52_q12 (n=12)
    #    - Llama-3.1: w52_l01 .. w52_l12 (n=12)
    # Total confirmatory cryptographic os.urandom worlds: 28 Qwen + 28 Llama + 16 Gemma = 72 fresh worlds!
    specs: list[tuple[str, int, bool, int, int]] = []
    for i in range(1, 3):
        specs.append((f"dev51_q{i:02d}", 519000 + i, False, 16, 16))
        specs.append((f"dev51_l{i:02d}", 519100 + i, False, 16, 16))
    specs.append(("dev51_g01", 519201, True, 16, 16))

    for i in range(1, 17):
        specs.append((f"w51_q{i:02d}", 511000 + i, False, 16, 16))
    for i in range(1, 17):
        specs.append((f"w51_l{i:02d}", 512000 + i, False, 16, 16))
    for i in range(1, 17):
        specs.append((f"w51_g{i:02d}", 513000 + i, True, 16, 16))

    for i in range(1, 13):
        specs.append((f"w52_q{i:02d}", 521000 + i, False, 16, 16))
    for i in range(1, 13):
        specs.append((f"w52_l{i:02d}", 522000 + i, False, 16, 16))

    pub_worlds: dict[str, dict] = {}
    sealed_secrets: dict[str, dict] = {}

    for wid, pseed, heldout, n_ev_a, n_pr_a in specs:
        tmp_pub = w51.build_public_world_spec51(
            wid, pseed, heldout_lexicon=heldout, n_eval_alpha=n_ev_a, n_prac_alpha=n_pr_a
        )
        eval_ids = sorted(
            e.entity_id for e in tmp_pub.entities if e.split == "eval" and e.category in ("alpha", "gamma")
        )
        sec_bundle = w51.generate_cryptographic_secret_bits51(eval_ids)
        sealed_secrets[wid] = sec_bundle
        pub_worlds[wid] = {
            "world_id": wid,
            "public_seed": pseed,
            "heldout_lexicon": heldout,
            "n_eval_alpha": n_ev_a,
            "n_prac_alpha": n_pr_a,
            "n_eval_other": 12,
            "n_prac_other": 12,
            "prior_entropy_X_alpha_given_Z_bits": float(n_ev_a),
            "secret_commitment_sha256": sec_bundle["commitment_sha256"],
        }

    pub_payload = {
        "study": "study-31",
        "series": "P31",
        "secret_generation": "hardware_os_urandom_salted_sha256_commitment",
        "zero_secret_seed_in_public_manifest": True,
        "n_worlds_total": len(pub_worlds),
        "worlds": pub_worlds,
    }
    sec_payload = {
        "study": "study-31",
        "series": "P31",
        "warning": "SEALED OUTSIDE GIT REPOSITORY - HARDWARE OS.URANDOM SECRET ORIENTATIONS X",
        "secrets": sealed_secrets,
    }

    args.public_out.parent.mkdir(parents=True, exist_ok=True)
    args.sealed_secret_out.parent.mkdir(parents=True, exist_ok=True)
    pub_raw = json.dumps(pub_payload, indent=2) + "\n"
    sec_raw = json.dumps(sec_payload, indent=2) + "\n"
    args.public_out.write_text(pub_raw, encoding="utf-8")
    args.sealed_secret_out.write_text(sec_raw, encoding="utf-8")

    print(
        f"[generate_manifests51] Wrote {len(pub_worlds)} public specs to {args.public_out} "
        f"(sha12={hashlib.sha256(pub_raw.encode()).hexdigest()[:12]}) and sealed secrets to {args.sealed_secret_out} "
        f"(sha12={hashlib.sha256(sec_raw.encode()).hexdigest()[:12]})."
    )


if __name__ == "__main__":
    main()
