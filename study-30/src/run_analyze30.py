"""Entrypoint wrapper for `analyze30.py` preserving exact `study-30/PROTOCOL_LOCK.json` SHA-256 hashes."""
from __future__ import annotations

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (HERE, REPO / "study-27" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import info_bound38  # noqa: E402

if not hasattr(info_bound38, "fano_lower_bound_bits_per_fact"):
    info_bound38.fano_lower_bound_bits_per_fact = lambda p: info_bound38.fano_bits_from_score(2.0 * float(p) - 1.0)  # type: ignore[attr-defined]

import analyze30  # noqa: E402


if __name__ == "__main__":
    analyze30.main()
