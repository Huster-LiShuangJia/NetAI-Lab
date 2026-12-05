"""Figure 1: per-GPU compute vs interconnect bandwidth, 2016-2025 (log scale).

Data: evidence/hw_trend.csv (vendor datasheets, one source per row), copied
next to this repo as data/hw_trend.csv when the evidence folder is absent.

    python scripts/plot_fig1_hw_trend.py [path/to/hw_trend.csv]

Writes figures/fig1_hw_trend.{pdf,png,svg}. All multiples written in the
figure are computed from the CSV below, not typed in.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
from netai.plot import style  # noqa: E402

style.apply(8.0)
import matplotlib.pyplot as plt  # noqa: E402


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["short"] = df["gpu"].str.extract(r"\b([A-Z]\d{3})\b", expand=False)
    df["scaleout_GBps"] = df["scaleout_Gbps_per_gpu"] / 8.0       # unidirectional bytes
    df["nvlink_GBps_uni"] = df["nvlink_GBps_per_gpu"] / 2.0      # datasheet value is bidirectional
    return df


def main(csv_path: Path) -> None:
    df = load(csv_path)
    base = df.iloc[0]
    yrs = df["year"].to_numpy()
    series = [  # column, label, colour, marker
        ("dense_fp16_bf16_tflops", "稠密 FP16/BF16 算力", style.INK, "o"),
        ("nvlink_GBps_per_gpu", "机内 NVLink 带宽", style.GREY_D, "s"),
        ("scaleout_Gbps_per_gpu", "每卡横向扩展网卡带宽", style.BLUE_D, "D"),
    ]

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(style.FULL_W, 2.45),
                                 gridspec_kw=dict(width_ratios=[1.55, 1], wspace=0.42))

    # (a) growth relative to 2016 (P100 / DGX-1)
    end = df[df["year"] == 2024].iloc[0]
    last = df.iloc[-1]
    for col, lab, c, m in series:
        rel = df[col] / base[col]
        ax.plot(yrs, rel, color=c, marker=m, lw=1.4, ms=3.4, label=lab, clip_on=False, zorder=3)
    # end labels with multiples computed from the CSV
    mult = {col: end[col] / base[col] for col, *_ in series}
    mult_last = {col: last[col] / base[col] for col, *_ in series}
    ax.text(2023.8, mult["dense_fp16_bf16_tflops"] * 1.45, f"{mult['dense_fp16_bf16_tflops']:.0f}×",
            color=style.INK, fontsize=9, fontweight="bold", ha="right", va="bottom")
    ax.annotate(f"{mult['nvlink_GBps_per_gpu']:.1f}×", (2024, mult["nvlink_GBps_per_gpu"]),
                xytext=(2025.35, mult_last["nvlink_GBps_per_gpu"] * 0.97), color=style.GREY_D,
                fontsize=8.5, fontweight="bold", va="center", annotation_clip=False)
    ax.text(2025.35, mult_last["scaleout_Gbps_per_gpu"] * 1.02,
            f"{mult_last['scaleout_Gbps_per_gpu']:.0f}×", color=style.BLUE_D,
            fontsize=8.5, fontweight="bold", va="center")
    ax.text(2024.0, mult["scaleout_Gbps_per_gpu"] * 0.55, f"{mult['scaleout_Gbps_per_gpu']:.0f}×",
            color=style.BLUE_D, fontsize=8.5, fontweight="bold", ha="center", va="top")
    ax.set_yscale("log")
    ax.set_ylim(0.8, 300)
    ax.set_xlim(2015.6, 2025.4)
    ax.set_xticks(yrs)
    ax.set_xticklabels([])
    ax.tick_params(axis="x", pad=2)
    # 相邻年份（2016/2017、2024/2025）标签会重叠：交错成两行，保持 8.2 pt 可读字号
    for i, (y, g) in enumerate(zip(yrs, df["short"])):
        row = i % 2
        ax.annotate(f"{y}\n{g}", xy=(y, 0), xycoords=("data", "axes fraction"),
                    xytext=(0, -4 - row * 21), textcoords="offset points",
                    ha="center", va="top", fontsize=8.2, color=style.INK,
                    linespacing=1.15, annotation_clip=False)
    ax.set_yticks([1, 10, 100])
    ax.set_yticklabels(["1×", "10×", "100×"])
    ax.set_ylabel("相对 2016 年（P100）的倍数")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", handlelength=1.6, borderaxespad=0.1, labelspacing=0.3)
    style.panel_label(ax, "(a)")

    # (b) compute per unit of scale-out bandwidth: TFLOP/s per GB/s (= kFLOP per byte)
    ratio = df["dense_fp16_bf16_tflops"] / df["scaleout_GBps"]
    labels = list(df["short"])
    x = range(len(df))
    bars = bx.bar(x, ratio, width=0.62, color=style.BLUE_P, edgecolor=style.BLUE_D, lw=0.7, zorder=2)
    for xi, v in zip(x, ratio):
        bx.text(xi, v + 1.2, f"{v:.0f}" if v >= 10 else f"{v:.1f}", ha="center", va="bottom",
                fontsize=8.4, color=style.INK, family="Inconsolata")
    bx.set_xticks(list(x))
    bx.set_xticklabels(labels, fontsize=7.9)
    bx.set_ylabel("每 GB/s 网卡带宽对应的算力\n（TFLOP/s ÷ GB/s）")
    bx.set_ylim(0, max(ratio) * 1.18)
    bx.grid(axis="x", visible=False)
    bx.tick_params(axis="x", length=0)
    i24 = int(df.index[df["year"] == 2024][0])
    bx.text(0.03, 0.97, f"2016→2024：{ratio.iloc[i24] / ratio.iloc[0]:.0f}×", transform=bx.transAxes,
            fontsize=8.5, fontweight="bold", color=style.ORANGE_D, va="top")
    style.panel_label(bx, "(b)")

    out = REPO / "figures" / "fig1_hw_trend"
    paths = style.save(fig, out)
    print("\n".join(paths))
    print("multiples 2016->2024:", {k: round(v, 2) for k, v in mult.items()})
    print("multiples 2016->2025:", {k: round(v, 2) for k, v in mult_last.items()})
    print("TFLOPs per GB/s:", [round(v, 2) for v in ratio])


if __name__ == "__main__":
    # the release ships the table inside the package; in the author's tree it
    # lives one level up under evidence/
    default = REPO / "data" / "hw_trend.csv"
    if not default.exists():
        default = REPO.parent / "evidence" / "hw_trend.csv"
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else default)
