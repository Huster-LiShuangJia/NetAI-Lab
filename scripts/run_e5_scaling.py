#!/usr/bin/env python
"""E5: how per-GPU network bandwidth limits training scale-out (alpha-beta what-if).

(a) Data parallelism: scaling efficiency (compute time / step time) of a
    16-way data-parallel job versus per-GPU network bandwidth, for H100- and
    B200-class GPUs, between the no-overlap and ideal-overlap bounds.
(b) Tensor parallelism: share of a layer's time spent in the 4 AllReduces of
    Megatron-style TP (t = 8) versus interconnect bandwidth.

alpha and bus bandwidth of the real links come from E1
(``data/raw/alpha_beta.json``); NVLink points use vendor specifications.

Example::

    python scripts/run_e5_scaling.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from netai.model import alpha_beta as AB  # noqa: E402
from netai.model import training as TR  # noqa: E402

OUT = ROOT / "data" / "results" / "e5_scaling"
FIG = ROOT / "figures" / "fig_e5_scaling"


def gbps_link(gbps: float, alpha_s: float, name: str = "sweep") -> AB.Link:
    return AB.Link(name, alpha_s, gbps / 8 * AB.GB, "sweep")


def run(args):
    meas = AB.load_measured()
    rdma, tcp, pcie = meas["inter_rdma_all_reduce"], meas["inter_tcp_all_reduce"], meas["intra_pix_all_reduce"]
    accs = [TR.H100, TR.B200]

    # ---- (a) data parallel sweep ----
    bws = np.geomspace(args.bw_min, args.bw_max, 241)
    rows = []
    for acc in accs:
        for bw in bws:
            r = TR.dp_step(args.params, args.tokens, args.dp, acc, gbps_link(bw, rdma.alpha_s))
            rows.append(dict(accel=acc.name, bw_Gbps=bw, **r))
    dp = pd.DataFrame(rows)

    dp_points = {}
    for acc in accs:
        for lk, label in ((tcp, "tcp_25g_measured"), (rdma, "rdma_400g_measured")):
            r = TR.dp_step(args.params, args.tokens, args.dp, acc, lk)
            dp_points[f"{acc.name}/{label}"] = dict(bw_Gbps=lk.busbw_Gbps, alpha_us=lk.alpha_s * 1e6, **r)
    hide = {acc.name: TR.dp_hide_bandwidth(args.tokens, args.dp, acc) * 8 / AB.GB for acc in accs}

    # ---- (b) tensor parallel sweep ----
    tbw = np.geomspace(8, 12000, 241)
    trows = []
    for h in args.hidden:
        for bw in tbw:
            r = TR.tp_layer(h, args.seq, 1, args.tp, TR.H100, gbps_link(bw, pcie.alpha_s))
            trows.append(dict(h=h, bw_Gbps=bw, **r))
    tp = pd.DataFrame(trows)

    links_b = [
        ("TCP 25G（实测）", tcp, True),
        ("PCIe 5.0 机内（实测）", pcie, True),
        ("RDMA 400G（实测）", rdma, True),
        ("NVLink H800（规格）", AB.spec_link("nvlink_h800", AB.NVLINK_H800_GBPS, pcie.alpha_s), False),
        ("NVLink H100（规格）", AB.spec_link("nvlink_h100", AB.NVLINK_H100_GBPS, pcie.alpha_s), False),
    ]
    tp_points = []
    for label, lk, measured in links_b:
        for h in args.hidden:
            r = TR.tp_layer(h, args.seq, 1, args.tp, TR.H100, lk)
            tp_points.append(dict(link=label, measured=measured, h=h, bw_Gbps=lk.busbw_Gbps,
                                  alpha_us=lk.alpha_s * 1e6, **r))

    OUT.mkdir(parents=True, exist_ok=True)
    dp.to_csv(OUT / "dp_sweep.csv", index=False, float_format="%.6g")
    tp.to_csv(OUT / "tp_sweep.csv", index=False, float_format="%.6g")
    summary = {
        "params": dict(dp_params=args.params, tokens_per_gpu=args.tokens, dp=args.dp, tp=args.tp,
                       seq=args.seq, hidden=args.hidden, grad_bytes=2, bucket_MiB=25,
                       accelerators={a.name: dict(peak_TFLOPS=a.peak_flops / 1e12, mfu=a.mfu) for a in accs},
                       links={k: dict(alpha_us=v.alpha_s * 1e6, busbw_GBps=v.busbw_Bps / AB.GB, source=v.source)
                              for k, v in meas.items()}),
        "dp_points": dp_points,
        "dp_hide_bandwidth_Gbps": hide,
        "tp_points": tp_points,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    figure(dp, tp, dp_points, hide, tp_points, args)
    return summary


def figure(dp, tp, dp_points, hide, tp_points, args):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from netai.plot import style

    style.apply()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(style.FULL_W, 2.75), gridspec_kw=dict(wspace=0.30, width_ratios=[1.25, 1]))
    fs = 7.2

    # ---------- (a) data parallel ----------
    cols = {"H100": (style.BLUE_D, style.BLUE_P), "B200": (style.PURPLE_D, style.PURPLE_P)}
    for name, (dark, pale) in cols.items():
        d = dp[dp.accel == name]
        ax1.fill_between(d.bw_Gbps, 100 * d.eff_no_overlap, 100 * d.eff_ideal_overlap, color=pale, lw=0, zorder=1)
        ax1.plot(d.bw_Gbps, 100 * d.eff_ideal_overlap, color=dark, lw=1.4, zorder=3)
        ax1.plot(d.bw_Gbps, 100 * d.eff_no_overlap, color=dark, lw=1.0, ls=(0, (3.2, 1.6)), zorder=3)
        b = hide[name]   # bandwidth that just hides the AllReduce under the backward pass
        ax1.plot([b], [100], marker="v", ms=4.2, color=dark, zorder=6, clip_on=False)
    bh, bb = hide["H100"], hide["B200"]
    ax1.text(bh * 0.93, 103.5, f"{bh:.0f} Gb/s", ha="right", va="bottom", fontsize=fs, color=style.BLUE_D)
    ax1.text(bb * 1.07, 103.5, f"{bb:.0f} Gb/s", ha="left", va="bottom", fontsize=fs, color=style.PURPLE_D)

    tcp, rdma = dp_points["H100/tcp_25g_measured"], dp_points["H100/rdma_400g_measured"]
    rdma_b2 = dp_points["B200/rdma_400g_measured"]
    ax1.vlines(tcp["bw_Gbps"], 0, 100 * tcp["eff_ideal_overlap"], color=style.ORANGE_D, lw=0.8, ls=":", zorder=2)
    ax1.vlines(rdma["bw_Gbps"], 0, 100, color=style.BLUE_D, lw=0.8, ls=":", zorder=2)
    ax1.text(rdma["bw_Gbps"] * 0.94, 1.2, "RDMA 400G\n实测", color=style.BLUE_D, fontsize=fs, va="bottom", ha="right",
             linespacing=1.1)
    for p, c in ((tcp, style.BLUE_D), (rdma, style.BLUE_D), (rdma_b2, style.PURPLE_D)):
        ax1.plot([p["bw_Gbps"]] * 2, [100 * p["eff_no_overlap"], 100 * p["eff_ideal_overlap"]], ls="none",
                 marker="o", ms=3.4, mfc="white", mec=c, mew=1.0, zorder=7)
    # ranges are read off the "%" axis; the unit is left out so the label fits between the curves
    pct = lambda p: f"{100 * p['eff_no_overlap']:.0f}–{100 * p['eff_ideal_overlap']:.0f}"
    ax1.text(tcp["bw_Gbps"] * 1.07, 1.2, "TCP 25G 实测", ha="left", va="bottom", fontsize=fs, color=style.ORANGE_D)
    ax1.text(tcp["bw_Gbps"] * 0.74, 21.5, pct(tcp), ha="center", va="bottom", fontsize=fs, color=style.BLUE_D)
    # centre the H100 range label in the gap between the two "ideal overlap" curves at y = 88 %
    import numpy as np
    def _x_at(name, y):
        d = dp[dp.accel == name].sort_values("bw_Gbps")
        return float(np.exp(np.interp(y / 100, d.eff_ideal_overlap, np.log(d.bw_Gbps))))
    x_lab = float(np.sqrt(_x_at("H100", 88) * _x_at("B200", 88)))
    ax1.text(x_lab, 88, pct(rdma), ha="center", va="center", fontsize=fs, color=style.BLUE_D)
    ax1.text(rdma["bw_Gbps"] * 1.08, 89, pct(rdma_b2), ha="left", va="center", fontsize=fs, color=style.PURPLE_D)
    ax1.set_xscale("log")
    ax1.set_xlim(args.bw_min, args.bw_max)
    ax1.set_ylim(0, 112)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_xticks([10, 25, 100, 200, 400, 800])
    ax1.set_xticklabels(["10", "25", "100", "200", "400", "800"])
    ax1.minorticks_off()
    ax1.set_xlabel("每卡网络带宽（Gb/s，对数坐标）")
    ax1.set_ylabel("扩展效率（%）")
    ax1.legend(handles=[Line2D([], [], color=style.BLUE_D, lw=1.4, label="H100 级"),
                        Line2D([], [], color=style.PURPLE_D, lw=1.4, label="B200 级"),
                        Line2D([], [], color=style.GREY_D, lw=1.4, label="理想重叠（上界）"),
                        Line2D([], [], color=style.GREY_D, lw=1.0, ls=(0, (3.2, 1.6)), label="不重叠（下界）")],
               loc="upper left", bbox_to_anchor=(0.0, 1.02), handlelength=2.0, fontsize=fs, labelspacing=0.35)
    style.panel_label(ax1, "(a)", x=-0.13, y=1.01)

    # ---------- (b) tensor parallel ----------
    order = ["TCP 25G（实测）", "PCIe 5.0 机内（实测）", "RDMA 400G（实测）", "NVLink H800（规格）", "NVLink H100（规格）"]
    short = {"TCP 25G（实测）": "TCP\n25G", "PCIe 5.0 机内（实测）": "PCIe\n机内", "RDMA 400G（实测）": "RDMA\n400G",
             "NVLink H800（规格）": "NVLink\nH800", "NVLink H100（规格）": "NVLink\nH100"}
    big, small = args.hidden
    w = 0.38
    labels = []
    for i, name in enumerate(order):
        pts = {p["h"]: p for p in tp_points if p["link"] == name}
        measured = pts[big]["measured"]
        bw = pts[big]["bw_Gbps"]
        for h, dx, c in ((big, -w / 2, style.GREEN_D), (small, w / 2, style.GREEN_S)):
            v = 100 * pts[h]["comm_share"]
            if measured:
                ax2.bar(i + dx, v, w, color=c, edgecolor=c, lw=0.6, zorder=3)
            else:
                ax2.bar(i + dx, v, w, color="white", edgecolor=c, hatch="//////", lw=0.8, zorder=3)
            ax2.text(i + dx, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=6.9,
                     color=style.GREEN_D if h == big else style.MUTED)
        bw_txt = f"{bw:.0f}G" if bw < 1000 else f"{bw / 1000:.1f}T"
        labels.append(f"{short[name]}\n{bw_txt}")
    ax2.set_xticks(range(len(order)))
    ax2.set_xticklabels(labels, fontsize=6.9, linespacing=1.15)
    ax2.tick_params(axis="x", length=0)
    ax2.set_xlim(-0.6, len(order) - 0.4)
    ax2.set_ylim(0, 112)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.grid(axis="x", visible=False)
    ax2.set_ylabel("张量并行通信占比（%）")
    ax2.legend(handles=[Patch(fc=style.GREEN_D, ec=style.GREEN_D, label=f"h = {big}"),
                        Patch(fc=style.GREEN_S, ec=style.GREEN_S, label=f"h = {small}"),
                        Patch(fc="white", ec=style.GREY_D, hatch="//////", label="规格值（其余为实测）")],
               loc="upper right", bbox_to_anchor=(1.0, 1.02), fontsize=fs, handlelength=1.4, labelspacing=0.35)
    style.panel_label(ax2, "(b)", x=-0.13, y=1.01)
    style.save(fig, FIG)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--params", type=float, default=7e9, help="parameters of the DP model")
    ap.add_argument("--tokens", type=float, default=16384, help="tokens per GPU per optimizer step")
    ap.add_argument("--dp", type=int, default=16, help="data-parallel degree")
    ap.add_argument("--tp", type=int, default=8, help="tensor-parallel degree")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--hidden", type=int, nargs=2, default=[12288, 4096])
    ap.add_argument("--bw-min", type=float, default=10)
    ap.add_argument("--bw-max", type=float, default=800)
    args = ap.parse_args(argv)
    s = run(args)
    print("hide-bandwidth (Gb/s):", {k: round(v, 1) for k, v in s["dp_hide_bandwidth_Gbps"].items()})
    for k, v in s["dp_points"].items():
        print(f"DP {k:28s} bw={v['bw_Gbps']:7.1f} Gb/s  comm/comp={v['comm_to_comp']:.3f}  "
              f"eff no-overlap={v['eff_no_overlap']:.3f} ideal={v['eff_ideal_overlap']:.3f}")
    for p in s["tp_points"]:
        print(f"TP h={p['h']:5d} {p['link']:18s} bw={p['bw_Gbps']:8.1f} Gb/s  share={p['comm_share']:.3f}  "
              f"comm={p['t_comm_s'] * 1e3:.3f} ms comp={p['t_comp_s'] * 1e3:.3f} ms")


if __name__ == "__main__":
    main()
