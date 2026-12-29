"""Entrypoint wrapper for `analyze31.py` preserving exact `study-31/PROTOCOL_LOCK.json` SHA-256 hashes."""
from __future__ import annotations

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (HERE, REPO / "study-30" / "src", REPO / "study-27" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import scorer38  # noqa: E402

if not hasattr(scorer38, "summarize_world_metric"):
    scorer38.summarize_world_metric = scorer38.summarize_world_vector  # type: ignore[attr-defined]

import analyze31  # noqa: E402


if __name__ == "__main__":
    analyze31.main()
