#!/usr/bin/env python3
"""Draw the NetAI-Lab logo into assets/.

Mark: a blue "network planet" (an icosahedral mesh of nodes and links on a
sphere) with an orange orbit ring that passes behind it and in front of it --
networking and AI interlocked, the report's two-way thesis.  Colours follow
图 2: blue = the network side (AI4Net), orange = the AI side (Net4AI).
Wordmark: "Net" in Roboto Bold blue; "A" and "I" drawn as node-link letters in
orange (every stroke a link, every joint a node); "-Lab" in ink.
Tagline: "AI4Net ⇄ Net4AI" (the two halves of 图 2).

    python scripts/plot_logo.py   # assets/netai-lab-logo.{pdf,svg,png}  (mark + wordmark + tagline)
                                  # assets/netai-lab-mark.{pdf,svg,png}  (mark only)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from netai.plot import style as S  # noqa: E402

S.apply(8.0)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.patches import Circle, Polygon  # noqa: E402

plt.rcParams["savefig.bbox"] = "standard"
MM2PT = 72 / 25.4
CAP = 0.711  # Roboto cap height in em

NAVY = "#1f4e79"     # Office blue, darker 50 %: planet rim
SKY = "#7fb2e5"      # planet highlight
RING = S.ORANGE_D    # orbit ring, front half
RING_BACK = S.ORANGE_D  # orbit ring, back half (same colour: depth comes from occlusion)


# ----------------------------------------------------------------------------- text
def _text(ax, x, y, s, color, weight, cap_mm):
    """Place text on the baseline; return the x of its right edge (data units, mm)."""
    t = ax.text(x, y, s, color=color, fontsize=cap_mm * MM2PT / CAP, fontweight=weight,
                family="Roboto", va="baseline", ha="left")
    fig = ax.figure
    fig.canvas.draw()
    bb = t.get_window_extent(renderer=fig.canvas.get_renderer())
    return ax.transData.inverted().transform((bb.x1, bb.y0))[0]


# ----------------------------------------------------------------------------- mark
def _icosahedron():
    p = (1 + 5 ** 0.5) / 2
    v = np.array([(-1, p, 0), (1, p, 0), (-1, -p, 0), (1, -p, 0),
                  (0, -1, p), (0, 1, p), (0, -1, -p), (0, 1, -p),
                  (p, 0, -1), (p, 0, 1), (-p, 0, -1), (-p, 0, 1)], float)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    d = np.linalg.norm(v[:, None] - v[None], axis=2)
    edges = [(i, j) for i in range(12) for j in range(i + 1, 12) if d[i, j] < 1.2]
    return v, edges


def _rotation(rx_deg, ry_deg, rz_deg):
    a, b, c = np.radians([rx_deg, ry_deg, rz_deg])
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return rz @ ry @ rx


def _ellipse(c, a, b, tilt_deg, t):
    th = np.radians(tilt_deg)
    x, y = a * np.cos(t), b * np.sin(t)
    return np.stack([c[0] + x * np.cos(th) - y * np.sin(th),
                     c[1] + x * np.sin(th) + y * np.cos(th)], axis=1)


def draw_mark(ax, c, r):
    """Network planet of radius ``r`` (mm) centred at ``c`` with its orbit ring."""
    c = np.asarray(c, float)
    ring_lw = 0.15 * r * MM2PT
    halo = 0.07 * r * MM2PT
    a, b, tilt = 1.50 * r, 0.40 * r, 16.0

    # the whole ring first, behind the planet; the front half is drawn again on top
    t = np.linspace(0, 2 * np.pi, 360)
    p = _ellipse(c, a, b, tilt, t)
    ax.plot(p[:, 0], p[:, 1], color=RING_BACK, lw=ring_lw, solid_capstyle="butt",
            solid_joinstyle="round", zorder=1)

    # planet: radial gradient from a navy rim to a sky highlight (top left), vector circles
    c0, c1 = np.array(to_rgb(NAVY)), np.array(to_rgb(SKY))
    hi = np.array([-0.36, 0.40]) * r
    n = 40
    ax.add_patch(Circle(c, r, fc=NAVY, ec="white", lw=halo, zorder=2))
    for k in range(1, n):
        f = k / (n - 1)
        ax.add_patch(Circle(c + hi * f, r * (1 - 0.86 * f), fc=c0 + (c1 - c0) * f ** 1.15,
                            ec="none", zorder=2))

    # network on the planet: icosahedral mesh, great-circle links, front side only
    v, edges = _icosahedron()
    v = v @ _rotation(-24, 32, 8).T
    for i, j in edges:
        w = np.arccos(np.clip(v[i] @ v[j], -1, 1))
        s = np.linspace(0, 1, 24)[:, None]
        arc = (np.sin((1 - s) * w) * v[i] + np.sin(s * w) * v[j]) / np.sin(w)
        z = arc[:, 2].mean()
        if z < -0.05:
            continue
        alpha = 0.30 + 0.60 * float(np.clip(z, 0, 1))
        ax.plot(c[0] + 0.97 * r * arc[:, 0], c[1] + 0.97 * r * arc[:, 1], color="white",
                lw=0.045 * r * MM2PT, alpha=alpha, solid_capstyle="round", zorder=3)
    for q in v:
        if q[2] < 0.02:
            continue
        ax.add_patch(Circle(c + 0.97 * r * q[:2], r * (0.050 + 0.045 * q[2]), fc="white",
                            ec="none", alpha=0.55 + 0.45 * q[2], zorder=4))

    # front half of the ring, with a white halo where it crosses the planet
    t = np.linspace(np.pi, 2 * np.pi, 220)
    p = _ellipse(c, a, b, tilt, t)
    inside = np.linalg.norm(p - c, axis=1) < r * 1.08
    if inside.any():
        q = p[inside]
        ax.plot(q[:, 0], q[:, 1], color="white", lw=ring_lw + 2 * halo,
                solid_capstyle="butt", zorder=5)
    ax.plot(p[:, 0], p[:, 1], color=RING, lw=ring_lw, solid_capstyle="butt", zorder=6)

    # the "AI" satellite on the front of the ring, just right of the planet
    sat = _ellipse(c, a, b, tilt, np.array([1.74 * np.pi]))[0]
    ax.add_patch(Circle(sat, 0.17 * r, fc=RING, ec="white", lw=0.05 * r * MM2PT, zorder=7))
    half_w = np.hypot(a * np.cos(np.radians(tilt)), b * np.sin(np.radians(tilt)))
    return half_w + 0.5 * 0.15 * r  # half width of the mark incl. ring stroke


# ----------------------------------------------------------------------------- wordmark
def _node(ax, p, r, ring):
    ax.add_patch(Circle(p, r, fc=S.ORANGE_D, ec="white", lw=ring, zorder=5))


def _link(ax, p, q, lw):
    ax.plot([p[0], q[0]], [p[1], q[1]], color=S.ORANGE_D, lw=lw, solid_capstyle="butt", zorder=3)


def draw_wordmark(ax, x, y, h):
    """Wordmark with cap height ``h`` mm and baseline at ``y``; returns right edge."""
    stem, nr = 0.17 * h, 0.115 * h           # link width ≈ Roboto Bold stem; node radius
    lw, ring = stem * MM2PT, 0.012 * h * MM2PT
    cur = _text(ax, x, y, "Net", S.BLUE_D, "bold", h) + 0.12 * h
    top, bot = y + h - 0.85 * nr, y + 0.85 * nr   # nodes overshoot cap/baseline slightly
    w = 0.98 * h                                   # Roboto Bold "A" is ≈ 0.95 cap wide
    apex, lf, rf = (cur + w / 2, top), (cur + 0.85 * nr, bot), (cur + w - 0.85 * nr, bot)
    k = 0.44                                       # crossbar height along the legs
    cl = (lf[0] + (apex[0] - lf[0]) * k, lf[1] + (apex[1] - lf[1]) * k)
    cr = (rf[0] + (apex[0] - rf[0]) * k, rf[1] + (apex[1] - rf[1]) * k)
    for p, q in ((apex, lf), (apex, rf), (cl, cr)):
        _link(ax, p, q, lw)
    for p in (apex, lf, rf, cl, cr):
        _node(ax, p, nr, ring)
    cur += w + 0.20 * h
    _link(ax, (cur, bot), (cur, top), lw)
    for p in ((cur, bot), (cur, top)):
        _node(ax, p, nr, ring)
    return _text(ax, cur + nr + 0.10 * h, y, "-Lab", S.INK, "medium", h)


def _arrow(ax, x0, x1, y, lw_mm, head, color):
    """Horizontal arrow from x0 to x1 (head at x1)."""
    d = np.sign(x1 - x0)
    ax.plot([x0, x1 - d * head * 0.8], [y, y], color=color, lw=lw_mm * MM2PT,
            solid_capstyle="butt", zorder=3)
    ax.add_patch(Polygon([(x1, y), (x1 - d * head, y + 0.55 * head), (x1 - d * head, y - 0.55 * head)],
                         closed=True, fc=color, ec="none", zorder=3))


def draw_tagline(ax, x, y, h):
    """'AI4Net ⇄ Net4AI' with cap height ``h`` on baseline ``y``; returns right edge."""
    cur = _text(ax, x, y, "AI4Net", S.BLUE_D, "medium", h) + 0.30 * h
    L, head = 1.25 * h, 0.36 * h
    _arrow(ax, cur, cur + L, y + 0.70 * h, 0.075 * h, head, S.MUTED)
    _arrow(ax, cur + L, cur, y + 0.22 * h, 0.075 * h, head, S.MUTED)
    return _text(ax, cur + L + 0.30 * h, y, "Net4AI", S.ORANGE_D, "medium", h)


# ----------------------------------------------------------------------------- layout
def draw_lockup(ax, x, y, h):
    """Mark + wordmark + tagline; ``y`` is the tagline baseline; returns right edge."""
    th = 0.40 * h                     # tagline cap height
    gap = 0.46 * h                    # wordmark baseline above the tagline cap
    yw = y + th + gap                 # wordmark baseline
    r = 0.92 * h                      # planet radius
    cy = (y + yw + h) / 2             # centre of the text block
    half = draw_mark(ax, (x + 1.45 * r, cy), r)
    tx = x + 1.45 * r + half + 0.30 * h
    right = draw_wordmark(ax, tx, yw, h)
    right = max(right, draw_tagline(ax, tx + 0.02 * h, y, th))
    return right


def _save(fig, stem: Path):
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".svg"))
    fig.savefig(stem.with_suffix(".png"), dpi=300, facecolor="white")


def _canvas(W, H):
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off")
    return fig, ax


def main(out_dir: Path = ROOT / "assets", h: float = 9.0) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    pad = 0.35 * h
    # lockup: measure on a scratch canvas, then draw on a canvas that fits exactly
    fig, ax = _canvas(260, 60)
    right = draw_lockup(ax, 0, 10, h)
    plt.close(fig)
    th, gap, r = 0.40 * h, 0.46 * h, 0.92 * h
    text_h = th + gap + h
    H = max(text_h, 2 * r) + 2 * pad
    W = right + 2 * pad
    fig, ax = _canvas(W, H)
    draw_lockup(ax, pad, (H - text_h) / 2, h)
    stem = out_dir / "netai-lab-logo"
    _save(fig, stem)
    plt.close(fig)

    # mark only (square canvas)
    r = 10.0
    side = 2 * 1.62 * r
    fig, ax = _canvas(side, side)
    draw_mark(ax, (side / 2, side / 2), r)
    _save(fig, out_dir / "netai-lab-mark")
    plt.close(fig)
    return stem


if __name__ == "__main__":
    print(main())
