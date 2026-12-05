#!/usr/bin/env python
"""Draw fig_e4_anomaly from data/results/e4/summary.csv.

(a) F1 on the in-distribution hold-out vs the official KDDTest+ per model;
(b) recall on known vs novel attack types in KDDTest+ per model; diamonds show
    supervised models re-thresholded to the same 5 % validation false-positive
    rate as the unsupervised detectors.

Usage:  python scripts/run_e4_figure.py [--results data/results/e4]
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from netai.ai4net.models import ALL_MODELS, SUPERVISED  # noqa: E402
from netai.plot import style  # noqa: E402

LABEL = {"LR": "逻辑\n回归", "RF": "随机\n森林", "HGB": "梯度\n提升树", "MLP": "多层\n感知机",
         "IForest": "孤立\n森林", "Mahalanobis": "马氏\n距离"}


def cell(s, model, split, op="default"):
    r = s[(s.model == model) & (s.split == split) & (s.operating == op)]
    assert len(r) == 1, (model, split, op)
    return r.iloc[0]


def group_header(ax, x0, x1, text, y=1.02):
    ax.annotate("", xy=(x0, y), xytext=(x1, y), xycoords=("data", "axes fraction"),
                arrowprops=dict(arrowstyle="-", color=style.SPINE, lw=0.7))
    ax.text((x0 + x1) / 2, y + 0.015, text, transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", fontsize=8.1, color=style.MUTED)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=ROOT / "data" / "results" / "e4")
    ap.add_argument("--out", type=Path, default=ROOT / "figures" / "fig_e4_anomaly")
    a = ap.parse_args()
    s = pd.read_csv(a.results / "summary.csv")

    style.apply(base_size=8)
    fig, (axa, axb) = style.figure(width="full", height=2.55, ncols=2,
                                   gridspec_kw=dict(wspace=0.22))
    x = np.arange(len(ALL_MODELS))
    w = 0.36
    nsup = len(SUPERVISED)

    # ---- (a) F1: in-distribution vs official test --------------------------------
    f_in = np.array([cell(s, m, "in_dist")["f1_mean"] for m in ALL_MODELS])
    e_in = np.array([cell(s, m, "in_dist")["f1_std"] for m in ALL_MODELS])
    f_te = np.array([cell(s, m, "test")["f1_mean"] for m in ALL_MODELS])
    e_te = np.array([cell(s, m, "test")["f1_std"] for m in ALL_MODELS])
    ek = dict(elinewidth=0.7, capsize=1.5, ecolor=style.INK)
    axa.bar(x - w / 2, f_in, w, color=style.BLUE_D, label="同分布验证集",
            yerr=e_in, error_kw=ek)
    axa.bar(x + w / 2, f_te, w, color=style.ORANGE_D, label="官方测试集 KDDTest+",
            yerr=e_te, error_kw=ek)
    for i in range(len(x)):
        d = (f_te[i] - f_in[i]) * 100
        axa.text(x[i] + w / 2, f_te[i] + e_te[i] + 0.015, f"{d:+.0f}".replace("-", "−"),
                 ha="center", va="bottom", fontsize=7.9, color=style.RED_D)
    axa.set_ylim(0, 1.18)
    axa.set_yticks(np.arange(0, 1.01, 0.2))
    axa.set_ylabel("F1 分数")

    # ---- (b) recall: known vs novel attack types on KDDTest+ ----------------------
    rk = np.array([cell(s, m, "test")["recall_known_mean"] for m in ALL_MODELS])
    ekk = np.array([cell(s, m, "test")["recall_known_std"] for m in ALL_MODELS])
    rn = np.array([cell(s, m, "test")["recall_novel_mean"] for m in ALL_MODELS])
    enn = np.array([cell(s, m, "test")["recall_novel_std"] for m in ALL_MODELS])
    axb.bar(x - w / 2, rk, w, color=style.BLUE_D, label="已知类型攻击", yerr=ekk, error_kw=ek)
    axb.bar(x + w / 2, rn, w, color=style.ORANGE_D, label="新型攻击（训练集未出现）",
            yerr=enn, error_kw=ek)
    for i in range(len(x)):
        for xx, v in ((x[i] - w / 2, rk[i]), (x[i] + w / 2, rn[i])):
            axb.text(xx, 0.025, f"{v * 100:.0f}", ha="center", va="bottom", fontsize=7.9,
                     color="white")
    rfpr = np.array([cell(s, m, "test", "fpr")["recall_novel_mean"] for m in SUPERVISED])
    fpr_def = {m: cell(s, m, "test")["fpr_mean"] for m in SUPERVISED}
    fpr_cal = {m: cell(s, m, "test", "fpr")["fpr_mean"] for m in SUPERVISED}
    xs = x[:nsup] + w / 2
    for xi, lo, hi in zip(xs, rn[:nsup], rfpr):
        axb.plot([xi, xi], [lo, hi], color=style.ORANGE_S, lw=0.8, ls=(0, (2, 1.5)),
                 zorder=3)
    axb.scatter(xs, rfpr, marker="D", s=14, facecolor="white", edgecolor=style.ORANGE_D,
                linewidth=1.0, zorder=4, label="新型攻击，阈值改为验证集 5% 误报")
    i_rf = SUPERVISED.index("RF")
    axb.annotate(f"随机森林重设阈值：召回 {rn[i_rf] * 100:.0f}→{rfpr[i_rf] * 100:.0f}\n"
                 f"代价：测试集误报 {fpr_def['RF'] * 100:.1f}%→{fpr_cal['RF'] * 100:.1f}%",
                 xy=(xs[i_rf], rfpr[i_rf] + 0.03), xytext=(-0.5, 1.105),
                 fontsize=8.1, color=style.INK, ha="left", va="center", linespacing=1.25,
                 arrowprops=dict(arrowstyle="-", color=style.MUTED, lw=0.6,
                                 shrinkA=0, shrinkB=1))
    axb.set_ylim(0, 1.18)
    axb.set_yticks(np.arange(0, 1.01, 0.2))
    axb.set_yticklabels([f"{v:.0f}" for v in np.arange(0, 101, 20)])
    axb.set_ylabel("测试集召回率（%）")

    for ax, tag in ((axa, "(a)"), (axb, "(b)")):
        ax.set_xticks(x)
        ax.set_xticklabels([LABEL[m] for m in ALL_MODELS], fontsize=8.4, linespacing=1.0)
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.6, len(x) - 0.4)
        ax.axvline(nsup - 0.5, ymax=1.02 / 1.18, color=style.SPINE, lw=0.6, ls=(0, (3, 2)))
        ax.grid(axis="x", visible=False)
        group_header(ax, -0.45, nsup - 0.6, "监督（有攻击标签）")
        group_header(ax, nsup - 0.4, len(x) - 0.55, "无监督（仅正常流量）")
        style.panel_label(ax, tag, y=1.03)
        h, l = ax.get_legend_handles_labels()
        order = sorted(range(len(l)), key=lambda k: ("阈值" in l[k], k))
        ax.legend([h[k] for k in order], [l[k] for k in order], loc="upper left", bbox_to_anchor=(0.0, -0.17), ncol=1, fontsize=8.1,
                  handlelength=1.2, handletextpad=0.4, borderaxespad=0.0, labelspacing=0.25)
    style.save(fig, a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
