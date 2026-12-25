"""Generate English vector PDF figures for Series P19 (E11..E12, 4B from scratch).

Delegates directly to ../paper/generate_figures_en.py (`plot_p19`).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))
import generate_figures_en as gf  # noqa: E402


if __name__ == "__main__":
    gf.reset_rc(9.6)
    gf.plot_p19()
    print(f"[figures19] Rendered 5 English P19 vector PDF charts into {gf.OUT}")
