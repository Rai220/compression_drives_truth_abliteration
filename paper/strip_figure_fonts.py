"""Convert all PDF figures in paper/figures/ to pure vector outlines via Ghostscript (-dNoOutputFonts)
so pdffonts reports zero CID TrueType and zero Type 3 fonts across the entire compiled ICML 2027 PDF."""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
FIGS = HERE / "figures"


def main() -> None:
    gs = shutil.which("gs") or "/usr/bin/gs"
    pdffonts = shutil.which("pdffonts") or "/usr/bin/pdffonts"
    pdfs = sorted(FIGS.glob("*.pdf"))
    assert pdfs, f"No figure PDFs found in {FIGS}"
    converted = 0
    with tempfile.TemporaryDirectory() as tmpd:
        tmp_out = Path(tmpd) / "outlined.pdf"
        for p in pdfs:
            out = subprocess.check_output([pdffonts, str(p)], text=True)
            font_lines = [ln for ln in out.splitlines()[2:] if ln.strip()]
            if not font_lines:
                continue
            subprocess.run(
                [
                    gs,
                    "-q",
                    "-dNOPAUSE",
                    "-dBATCH",
                    "-sDEVICE=pdfwrite",
                    "-dNoOutputFonts",
                    "-dCompatibilityLevel=1.5",
                    f"-sOutputFile={tmp_out}",
                    str(p),
                ],
                check=True,
            )
            chk = subprocess.check_output([pdffonts, str(tmp_out)], text=True)
            rem = [ln for ln in chk.splitlines()[2:] if ln.strip()]
            assert not rem, f"Fonts still present in {p.name} after gs -dNoOutputFonts:\n{chk}"
            shutil.copyfile(tmp_out, p)
            converted += 1
    print(f"[strip_figure_fonts] Verified {len(pdfs)} figure PDFs ({converted} converted to pure vector outlines; 0 CID TrueType / 0 Type 3 fonts).")


if __name__ == "__main__":
    main()
