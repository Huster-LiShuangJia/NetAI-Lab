"""Shared figure style for every NetAI-Lab chart.

Palette: an Office tint ladder. Pale tints fill areas; saturated tones are
reserved for data marks, text accents and arrows.
Fonts: Roboto for Latin text and digits, Noto Sans SC (Source Han Sans
lineage) for Chinese, Inconsolata for logged values.

Usage::

    from netai.plot import style
    style.apply()
    fig, ax = style.figure(width="full", height=2.4)
    ...
    style.save(fig, "figures/fig_x")   # writes .pdf, .png and .svg
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

# ---- palette (Office theme, accent + tints) ---------------------------------
INK = "#1f2328"        # main text
MUTED = "#4b515a"      # secondary text, axis labels
GRID = "#d5dbe3"       # grid lines
SPINE = "#70767e"      # axis lines

BLUE_D, BLUE_S, BLUE_P = "#2e75b6", "#9dc3e6", "#deebf7"
ORANGE_D, ORANGE_S, ORANGE_P = "#c55a11", "#f4b183", "#fbe5d6"
GREEN_D, GREEN_S, GREEN_P = "#548235", "#a9d18e", "#e2f0d9"
PURPLE_D, PURPLE_S, PURPLE_P = "#7030a0", "#c3a5dd", "#ece2f5"
GOLD_D, GOLD_S, GOLD_P = "#bf9000", "#ffd966", "#fff2cc"
GREY_D, GREY_S, GREY_P = "#5f6368", "#8b9198", "#e3e7ec"
RED_D = "#c00000"

#: default order for categorical series (saturated tones)
SERIES = [BLUE_D, ORANGE_D, GREEN_D, PURPLE_D, GOLD_D, GREY_D]
#: matching light tones (ranges, bands, secondary bars)
SERIES_LIGHT = [BLUE_S, ORANGE_S, GREEN_S, PURPLE_S, GOLD_S, GREY_S]

# ---- geometry ---------------------------------------------------------------
CM = 1 / 2.54
#: text width of the report (A4, 2.5 cm side margins) in inches
FULL_W = 15.6 * CM
HALF_W = 7.5 * CM

#: file names the figures may be built from.  A plain checkout can carry the
#: nine static files; scripts/fetch_fonts.py downloads the four variable fonts
#: instead (Google Fonts no longer publishes static files), so both are accepted.
_FONT_FILES = [
    "Roboto-Regular.ttf", "Roboto-Medium.ttf", "Roboto-Bold.ttf", "Roboto-Italic.ttf",
    "Roboto-V.ttf", "Roboto-Italic-V.ttf",
    "NotoSansSC-Regular.ttf", "NotoSansSC-Medium.ttf", "NotoSansSC-Bold.ttf",
    "NotoSansSC-V.ttf",
    "Inconsolata-Regular.ttf", "Inconsolata-Bold.ttf", "Inconsolata-V.ttf",
]

#: any one of these means the Chinese font arrived
_CJK_FONTS = {"NotoSansSC-Regular.ttf", "NotoSansSC-V.ttf"}


def _font_dirs():
    env = os.environ.get("NETAI_FONT_DIR")
    if env:
        yield Path(env)
    here = Path(__file__).resolve()
    yield here.parents[2] / "fonts"          # repo checkout: <repo>/fonts
    yield here.parent / "fonts"              # installed package: netai/plot/fonts
    yield Path.home() / ".local/share/fonts/figtools"
    yield Path.home() / ".local/share/fonts"


def register_fonts() -> list[str]:
    """Register bundled/user fonts with matplotlib; return the files found.

    Missing fonts are a cosmetic problem, not a numerical one, but a missing CJK
    font turns every Chinese label into tofu boxes, so say so once and suggest
    the two ways to fix it (script or environment variable).
    """
    found = []
    for d in _font_dirs():
        if not d.is_dir():
            continue
        for name in _FONT_FILES:
            p = d / name
            if p.is_file() and name not in found:
                font_manager.fontManager.addfont(str(p))
                found.append(name)
    if not _CJK_FONTS & set(found):
        import warnings
        warnings.warn(
            "Noto Sans SC not found: Chinese labels will fall back to the system "
            "font and may render as empty boxes. Run `python scripts/fetch_fonts.py` "
            "or point NETAI_FONT_DIR at a directory containing the fonts listed in "
            "netai/plot/style.py.",
            RuntimeWarning, stacklevel=2)
    return found


def apply(base_size: float = 9.2) -> None:
    """Apply the house rcParams. Sizes are at final print size (pt)."""
    register_fonts()
    plt.rcParams.update({
        "font.family": ["Roboto", "Noto Sans SC", "DejaVu Sans"],
        "font.size": base_size,
        "axes.titlesize": base_size + 0.4,
        "axes.labelsize": base_size,
        "axes.labelcolor": INK,
        "axes.edgecolor": SPINE,
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.unicode_minus": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "xtick.labelsize": base_size - 0.2,
        "ytick.labelsize": base_size - 0.2,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "legend.frameon": False,
        "legend.fontsize": base_size - 0.2,
        "lines.linewidth": 1.4,
        "lines.markersize": 3.6,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.dpi": 150,
    })


def figure(width="full", height=2.4, **kw):
    """Create a figure at final print size. width: 'full', 'half' or inches."""
    w = {"full": FULL_W, "half": HALF_W}.get(width, width)
    return plt.subplots(figsize=(w, height), **kw)


def panel_label(ax, text, x=-0.02, y=1.04):
    """Bold panel tag such as '(a)', placed above the top-left corner."""
    ax.text(x, y, text, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=plt.rcParams["font.size"] + 0.5, fontweight="bold", color=INK)


def save(fig, stem, formats=("pdf", "png", "svg")) -> list[str]:
    """Save a figure as <stem>.pdf/.png/.svg and close it."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    out = []
    for fmt in formats:
        p = stem.with_suffix("." + fmt)
        fig.savefig(p)
        out.append(str(p))
    plt.close(fig)
    return out
