"""Generate English vector PDF figures for Series P20 (E13..E15, 8B from scratch & forensic detector).

Delegates directly to ../paper/generate_figures_en.py (`plot_p20`).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))
import generate_figures_en as gf  # noqa: E402


if __name__ == "__main__":
    gf.reset_rc(9.5)
    gf.plot_p20()
    print(f"[figures20] Rendered 6 English P20 vector PDF charts into {gf.OUT}")
