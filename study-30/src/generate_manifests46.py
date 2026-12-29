"""Generate `PublicWorldSpec46` manifest (`Z`) and sealed cryptographic `os.urandom` secret orientation file (`X`).

Guarantees literal unconditional entropy H(X_alpha | Z) = 12.0 bits/world (`0` secret seed stored in Z):
  - `public_worlds_Z.json` (committed in `study-30/manifest/`): public seeds, world IDs, entity counts,
    and 128-bit salted SHA-256 commitments to `X`.
  - `sealed_secret_orientations_X.json` (stored outside `PublicWorldSpec46` in external lock vault until run completion):
    true `os.urandom` bit draws and 128-bit random salts matching the public commitments.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import world46  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--public-out", type=Path, required=True)
    ap.add_argument("--secret-out", type=Path, required=True)
    args = ap.parse_args()

    eval_ids = [f"{cat}_eval_{i:02d}" for cat in ("alpha", "gamma") for i in range(12)]

    world_defs: dict[str, dict[str, int]] = {}
    # 2 dev worlds for pre-lock calibration (never included in confirmatory summaries!)
    for i in range(1, 3):
        world_defs[f"w30_dev_{i:02d}"] = {"public_seed": 300000 + i, "n_eval_per_cat": 12, "n_prac_per_cat": 12}
    # 12 confirmatory primary Qwen3-4B worlds (`w30_q01..q12`)
    for i in range(1, 13):
        world_defs[f"w30_q{i:02d}"] = {"public_seed": 301000 + i, "n_eval_per_cat": 12, "n_prac_per_cat": 12}
    # 12 confirmatory independent replication Llama-3.1-8B worlds (`w30_l01..l12`)
    for i in range(1, 13):
        world_defs[f"w30_l{i:02d}"] = {"public_seed": 302000 + i, "n_eval_per_cat": 12, "n_prac_per_cat": 12}
    # 8 confirmatory Open-preserving full-parameter Pythia-1.4B worlds (`w30_p01..p08`)
    for i in range(1, 9):
        world_defs[f"w30_p{i:02d}"] = {"public_seed": 303000 + i, "n_eval_per_cat": 12, "n_prac_per_cat": 12}
    # 2 fixed public worlds for E46-inv (`w30_inv_z1`, `w30_inv_z2`), each paired with 3 independent os.urandom X draws!
    for i in range(1, 3):
        world_defs[f"w30_inv_z{i}"] = {"public_seed": 304000 + i, "n_eval_per_cat": 12, "n_prac_per_cat": 12}

    secrets: dict[str, dict] = {}
    public_worlds: dict[str, dict] = {}

    for wid, meta in sorted(world_defs.items()):
        if wid.startswith("w30_inv_z"):
            draw_commitments = {}
            for d_i in range(1, 4):
                d_key = f"{wid}_x{d_i}"
                sec = world46.generate_cryptographic_secret_bits(eval_ids)
                secrets[d_key] = sec
                draw_commitments[d_key] = sec["commitment_sha256"]
            public_worlds[wid] = {
                **meta,
                "secret_draw_commitments_sha256": draw_commitments,
            }
        else:
            sec = world46.generate_cryptographic_secret_bits(eval_ids)
            secrets[wid] = sec
            public_worlds[wid] = {
                **meta,
                "secret_commitment_sha256": sec["commitment_sha256"],
            }

    args.public_out.parent.mkdir(parents=True, exist_ok=True)
    args.secret_out.parent.mkdir(parents=True, exist_ok=True)
    args.public_out.write_text(
        json.dumps(
            {
                "study": "study-30",
                "generator": "PublicWorldSpec46_zero_secret_seed",
                "entropy_source_for_X": "os.urandom_256bit_external_sealed",
                "worlds": public_worlds,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    args.secret_out.write_text(
        json.dumps(
            {
                "study": "study-30",
                "entropy_source": "os.urandom",
                "secrets": secrets,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[generate_manifests46] Generated {len(public_worlds)} public specs and {len(secrets)} sealed cryptographic X draws.")


if __name__ == "__main__":
    main()
