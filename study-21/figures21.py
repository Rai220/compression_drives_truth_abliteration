"""Wrapper rendering the Series P21 English vector PDF figures via ../paper/generate_figures_en.py."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
GEN = HERE.parent / "paper" / "generate_figures_en.py"

if __name__ == "__main__":
    subprocess.run([sys.executable, "-B", str(GEN), "--only-p21"], check=True)
