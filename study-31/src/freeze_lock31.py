"""Freeze `study-31/PROTOCOL_LOCK.json` prior to external public GitHub pre-registration and confirmatory P31 GPU runs."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

FILES_TO_LOCK = (
    "study-31/PLAN.md",
    "study-31/protocol.json",
    "study-31/manifest/public_worlds_Z51.json",
    "study-31/src/world51.py",
    "study-31/src/runner51_gpu.py",
    "study-31/src/analyze31.py",
    "study-31/e54_cleanroom_p31_oracle.py",
    "study-31/tests/test_adversarial51.py",
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--sealed-x",
        type=Path,
        default=Path(os.environ.get("P31_SEALED_X_PATH", "sealed_secret_orientations_X51.json")),
    )
    ap.add_argument("--ext-lock", type=Path, default=None)
    args = ap.parse_args()

    locked: dict[str, str] = {}
    for rel in FILES_TO_LOCK:
        fp = REPO / rel
        if not fp.exists():
            raise FileNotFoundError(fp)
        locked[rel] = hashlib.sha256(fp.read_bytes()).hexdigest()

    sealed_sha = hashlib.sha256(args.sealed_x.read_bytes()).hexdigest()

    payload = {
        "study": "study-31",
        "series": "P31",
        "locked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "description": "Externally pre-registered protocol, generator, runner, analyzer, clean-room oracle, and salted os.urandom commitment lock for Series P31 (E51-E54).",
        "sealed_secret_orientations_X51_sha256": sealed_sha,
        "locked_files_sha256": locked,
    }
    raw = json.dumps(payload, indent=2) + "\n"
    lock_p = REPO / "study-31" / "PROTOCOL_LOCK.json"
    lock_p.write_text(raw, encoding="utf-8")

    if args.ext_lock is not None:
        args.ext_lock.parent.mkdir(parents=True, exist_ok=True)
        args.ext_lock.write_text(raw, encoding="utf-8")
    sha12 = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    print(f"[freeze_lock31] Wrote study-31/PROTOCOL_LOCK.json (sha12={sha12}, {len(locked)} files).")


if __name__ == "__main__":
    main()
