"""Smoke test for scripts/plot_logo.py: it writes the vector and raster logo files."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_logo_writes_files(tmp_path):
    spec = importlib.util.spec_from_file_location("plot_logo", ROOT / "scripts" / "plot_logo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    stem = mod.main(out_dir=tmp_path)
    for ext in (".pdf", ".svg", ".png"):
        f = stem.with_suffix(ext)
        assert f.is_file() and f.stat().st_size > 1000, f
