#!/usr/bin/env python3
"""Figure for E1: measured collective bandwidth and time vs message size."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, NullLocator

from netai.plot import style

REPO = Path(__file__).resolve().parents[1]

# (csv stem, short label, colour, line style, marker)
SERIES = [
    ("inter_rdma_all_reduce", "跨机 RDMA · AllReduce", style.BLUE_D, "-", "o"),
    ("intra_pix_all_reduce", "机内 PCIe · AllReduce", style.GREY_D, "-", "^"),
    ("inter_rdma_all_to_all", "跨机 RDMA · AllToAll", style.BLUE_S, "-", "s"),
    ("inter_tcp_all_reduce", "跨机 TCP · 1 条连接", style.ORANGE_D, "-", "D"),
    ("inter_tcp16_all_reduce", "跨机 TCP · 16 条连接", style.ORANGE_S, (0, (3, 1.5)), "v"),
]
GiB = 1 << 30


def size_axis(ax, lo, hi, ticks, labels):
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.set_xticklabels(labels)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(lo, hi)
    ax.set_xlabel("每个进程的消息大小")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(REPO / "data/raw"))
    ap.add_argument("--out", default=str(REPO / "figures/fig_e1_measured"))
    args = ap.parse_args()
    raw = Path(args.raw)
    style.apply(8.0)
    fig, (ax1, ax2) = style.figure("full", 2.6, ncols=2,
                                   gridspec_kw={"wspace": 0.30, "width_ratios": [1.18, 1]})
    data = {stem: pd.read_csv(raw / f"{stem}.csv") for stem, *_ in SERIES}

    # ---------------- (a) bus bandwidth, direct labels at line ends ----------------
    for stem, label, col, ls, mk in SERIES:
        d = data[stem]
        d = d[d.size_bytes >= 4096]
        ax1.plot(d.size_bytes, d.busbw_GBps, ls=ls, color=col, lw=1.35, marker=mk, ms=2.4,
                 markevery=2, zorder=3, clip_on=False)
    ax1.axhline(50, color=style.GREY_S, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax1.text(1 << 13, 50.9, "400 Gb/s 网卡线速 = 50 GB/s", color=style.MUTED, fontsize=7.9, va="bottom")
    end = {stem: float(data[stem].busbw_GBps.iloc[-1]) for stem, *_ in SERIES}
    x_lab = GiB * 1.35
    dy = {"inter_rdma_all_reduce": 1.4, "intra_pix_all_reduce": -1.4, "inter_rdma_all_to_all": 0.0,
          "inter_tcp_all_reduce": 1.7, "inter_tcp16_all_reduce": -0.3}
    for stem, label, col, ls, mk in SERIES:
        tc = style.BLUE_D if col == style.BLUE_S else (style.ORANGE_D if col == style.ORANGE_S else col)
        ax1.text(x_lab, end[stem] + dy[stem], f"{end[stem]:.1f}", color=tc, fontsize=8.1, va="center",
                 fontweight="bold" if stem == "inter_rdma_all_reduce" else "normal")
    fig.legend(ax1.get_lines()[:len(SERIES)], [s[1] for s in SERIES], loc="lower center",
               bbox_to_anchor=(0.5, 1.0), ncol=5, fontsize=7.9, handlelength=1.7, columnspacing=1.1,
               handletextpad=0.45, borderaxespad=0.0)
    ratio = end["inter_rdma_all_reduce"] / end["inter_tcp_all_reduce"]
    ax1.annotate("", xy=(GiB * 0.55, end["inter_rdma_all_reduce"] - 0.8),
                 xytext=(GiB * 0.55, end["inter_tcp_all_reduce"] + 0.8),
                 arrowprops=dict(arrowstyle="<->", color=style.INK, lw=0.6, shrinkA=0, shrinkB=0))
    ax1.text(GiB * 0.46, 13.5, f"{ratio:.1f} 倍", fontsize=8.3, color=style.INK, ha="right", fontweight="bold")
    size_axis(ax1, 1 << 12, GiB * 6, [1 << 12, 1 << 16, 1 << 20, 1 << 24, GiB],
              ["4 KiB", "64 KiB", "1 MiB", "16 MiB", "1 GiB"])
    ax1.set_ylim(0, 54)
    ax1.set_ylim(bottom=0)
    ax1.set_ylabel("总线带宽 busbw（GB/s）")
    style.panel_label(ax1, "(a)")

    # ---------------- (b) time per collective (log-log) ----------------
    for stem, label, col, ls, mk in SERIES:
        d = data[stem]
        ax2.plot(d.size_bytes, d.time_us, ls=ls, color=col, lw=1.35, marker=mk, ms=2.4, markevery=3, zorder=3)
    ax2.set_yscale("log")
    ax2.yaxis.set_major_locator(FixedLocator([10, 100, 1e3, 1e4, 1e5, 1e6]))
    ax2.set_yticklabels(["10 μs", "100 μs", "1 ms", "10 ms", "100 ms", "1 s"])
    ax2.yaxis.set_minor_locator(NullLocator())
    ax2.set_ylim(5, 1.2e6)
    size_axis(ax2, 6, GiB * 1.6, [8, 1 << 10, 1 << 20, GiB], ["8 B", "1 KiB", "1 MiB", "1 GiB"])
    ax2.set_ylabel("单次操作耗时")
    # alpha block (upper-left, empty region)
    alphas = []
    for stem, lab, col in [("intra_pix_all_reduce", "机内 PCIe", style.GREY_D),
                           ("inter_rdma_all_reduce", "跨机 RDMA", style.BLUE_D),
                           ("inter_tcp_all_reduce", "跨机 TCP", style.ORANGE_D)]:
        d = data[stem]
        alphas.append((lab, float(d[d.size_bytes <= 1024].time_us.median()), col))
    ax2.text(0.04, 0.95, "小消息耗时（固定开销 α）", transform=ax2.transAxes, fontsize=8.1, color=style.INK,
             va="top", fontweight="bold")
    for i, (lab, a, col) in enumerate(alphas):
        ax2.text(0.04, 0.84 - i * 0.095, f"{lab}  {a:.0f} μs", transform=ax2.transAxes, fontsize=8.1,
                 color=col, va="top")
    xs = np.array([1 << 22, GiB], dtype=float)
    ax2.plot(xs, xs / 47.9e9 * 1e6 * 0.38, color=style.GREY_S, lw=0.7, ls=(0, (3, 2)))
    ax2.text(1 << 23, 14, "虚线斜率为 1：\n带宽项主导", fontsize=7.9, color=style.MUTED,
             ha="left", va="center", linespacing=1.3)
    style.panel_label(ax2, "(b)")
    out = style.save(fig, args.out)
    print("\n".join(out))


if __name__ == "__main__":
    main()
