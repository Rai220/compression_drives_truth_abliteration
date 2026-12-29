"""Freeze `study-30/PROTOCOL_LOCK.json` (plus external backup) before launching confirmatory P30 GPU runs."""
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
    "study-30/PLAN.md",
    "study-30/protocol.json",
    "study-30/manifest/public_worlds_Z.json",
    "study-30/src/world46.py",
    "study-30/src/runner46_gpu.py",
    "study-30/src/run_e48_e49_gpu.py",
    "study-30/src/analyze30.py",
    "study-30/e50_end_to_end_oracle.py",
    "study-30/tests/test_adversarial46.py",
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sealed-x", type=Path, default=Path(os.environ.get("P30_SEALED_X_PATH", "sealed_secret_orientations_X.json")))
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
        "study": "study-30",
        "series": "P30",
        "locked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "description": "Pre-confirmatory protocol, generator, runner, oracle, and cryptographic commitment lock for Series P30 (E46-E50).",
        "sealed_secret_orientations_X_sha256": sealed_sha,
        "locked_files_sha256": locked,
    }
    raw = json.dumps(payload, indent=2) + "\n"
    lock_p = REPO / "study-30" / "PROTOCOL_LOCK.json"
    lock_p.write_text(raw, encoding="utf-8")

    if args.ext_lock is not None:
        args.ext_lock.parent.mkdir(parents=True, exist_ok=True)
        args.ext_lock.write_text(raw, encoding="utf-8")
    lock_sha12 = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    print(f"[freeze_lock30] Wrote study-30/PROTOCOL_LOCK.json (sha12={lock_sha12}, {len(locked)} files).")


if __name__ == "__main__":
    main()
