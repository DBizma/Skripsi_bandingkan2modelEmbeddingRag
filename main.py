"""Pintu masuk demo seminar hasil.

Cukup ketik dari folder ini:
    python main.py            # demo perbandingan model A dan model B
    python main.py --cek      # cocokkan peringkat dengan hasil resmi

Bila Python yang dipakai belum punya torch/transformers/numpy, program otomatis menjalankan ulang
dirinya dengan Python di folder venv (.venv di folder ini, atau ..\\eksperimen-rag\\.venv).
"""
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEMO = ROOT / "demo_bandingkan.py"
KANDIDAT_VENV = [ROOT / ".venv", ROOT.parent / "eksperimen-rag" / ".venv"]


def lengkap():
    return all(importlib.util.find_spec(m) for m in ("numpy", "torch", "transformers"))


def python_venv():
    for v in KANDIDAT_VENV:
        for p in (v / "Scripts" / "python.exe", v / "bin" / "python"):
            if p.exists():
                return p
    return None


def main():
    if not lengkap() and not os.environ.get("DEMO_SUDAH_ULANG"):
        py = python_venv()
        if py and Path(sys.executable).resolve() != py.resolve():
            env = dict(os.environ, DEMO_SUDAH_ULANG="1")
            sys.exit(subprocess.call([str(py), str(DEMO), *sys.argv[1:]], cwd=ROOT, env=env))
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    import runpy
    sys.argv = [str(DEMO), *sys.argv[1:]]
    runpy.run_path(str(DEMO), run_name="__main__")


if __name__ == "__main__":
    main()
