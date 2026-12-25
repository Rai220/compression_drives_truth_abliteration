"""Generate English vector PDF figures for Series P18 (E1..E10).

Delegates directly to ../paper/generate_figures_en.py (`plot_p18`).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))
import generate_figures_en as gf  # noqa: E402


if __name__ == "__main__":
    gf.reset_rc(10.0)
    gf.plot_p18()
    print(f"[figures18] Rendered 10 English P18 vector PDF charts into {gf.OUT}")
