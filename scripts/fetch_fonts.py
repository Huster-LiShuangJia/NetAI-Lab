#!/usr/bin/env python3
"""Download the fonts the figures use, into ``<repo>/fonts`` (or ``--dir``).

The figures are set in Roboto (Latin), Noto Sans SC (Chinese) and Inconsolata
(numbers). All three are free to redistribute, but Noto Sans SC alone is tens of
megabytes, so it does not live in the repository. Without it every Chinese label
falls back to the system font and can show up as empty boxes.

    python scripts/fetch_fonts.py             # into <repo>/fonts
    python scripts/fetch_fonts.py --dir ~/.local/share/fonts/figtools
    python scripts/fetch_fonts.py --mirror /path/to/fonts   # copy, no network

Google Fonts now publishes variable fonts (``*[wght].ttf``) rather than one file
per weight; matplotlib renders them at any weight, so one file per family covers
the whole range. Files already present are left alone, so re-running is free.
"""
from __future__ import annotations

import argparse
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

#: family -> (Google Fonts directory, variable-font file name)
SOURCES = {
    "Roboto": ("ofl/roboto", "Roboto[wdth,wght].ttf"),
    "Roboto Italic": ("ofl/roboto", "Roboto-Italic[wdth,wght].ttf"),
    "Noto Sans SC": ("ofl/notosanssc", "NotoSansSC[wght].ttf"),
    "Inconsolata": ("ofl/inconsolata", "Inconsolata[wdth,wght].ttf"),
}
BASE = "https://raw.githubusercontent.com/google/fonts/main"

#: what the file is called once downloaded; style.py looks for exactly these
TARGET = {
    "Roboto": "Roboto-V.ttf",
    "Roboto Italic": "Roboto-Italic-V.ttf",
    "Noto Sans SC": "NotoSansSC-V.ttf",
    "Inconsolata": "Inconsolata-V.ttf",
}


def download(url: str, dst: Path) -> None:
    if dst.is_file() and dst.stat().st_size > 0:
        print(f"  have {dst.name}")
        return
    req = urllib.request.Request(url, headers={"User-Agent": "netai-lab-fetch-fonts"})
    tmp = dst.with_suffix(".part")
    with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "wb") as fh:
        while chunk := r.read(1 << 20):
            fh.write(chunk)
    os.replace(tmp, dst)
    print(f"  got  {dst.name}  ({dst.stat().st_size / 1e6:.1f} MB)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=ROOT / "fonts",
                    help="where to put the files (default: <repo>/fonts)")
    ap.add_argument("--mirror", type=Path, default=None,
                    help="copy the four files from a local directory instead")
    ap.add_argument("--only", default="", help="comma list of families to fetch")
    args = ap.parse_args()
    args.dir.mkdir(parents=True, exist_ok=True)

    wanted = {f.strip() for f in args.only.split(",") if f.strip()} or set(SOURCES)
    failed = []
    for family, (subdir, name) in SOURCES.items():
        if family not in wanted:
            continue
        dst = args.dir / TARGET[family]
        if args.mirror:
            src = args.mirror / TARGET[family]
            if src.is_file():
                dst.write_bytes(src.read_bytes())
                print(f"  copy {dst.name}")
            else:
                failed.append(family)
            continue
        url = f"{BASE}/{subdir}/{name.replace('[', '%5B').replace(']', '%5D')}"
        try:
            download(url, dst)
        except (urllib.error.URLError, OSError) as exc:
            print(f"  FAIL {family}: {exc}", file=sys.stderr)
            failed.append(family)

    if failed:
        print(f"\n{len(failed)} font(s) missing: {', '.join(failed)}", file=sys.stderr)
        print(f"Put {', '.join(TARGET[f] for f in failed)} into {args.dir} by hand, or "
              "re-run with --mirror <dir> pointing at a copy.", file=sys.stderr)
        return 1
    print(f"\nfonts in {args.dir}. netai.plot.style picks them up automatically.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
