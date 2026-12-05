#!/usr/bin/env python
"""Download NSL-KDD (KDDTrain+.txt, KDDTest+.txt) and verify SHA-256.

Usage:  python scripts/run_e4_download.py [--dir data/external/nsl_kdd]

Tries the hf-mirror.com copy first without a proxy, then huggingface.co and a
GitHub raw copy through the environment proxy. See data/DATASETS.md.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from netai.ai4net import nslkdd  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", type=Path, default=nslkdd.DEFAULT_DIR)
    a = ap.parse_args()
    d = nslkdd.download(a.dir)
    for name, meta in nslkdd.FILES.items():
        print(f"  {d / name}  {meta['size']} bytes  sha256 {meta['sha256']}  OK")


if __name__ == "__main__":
    main()
