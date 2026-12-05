#!/usr/bin/env python
"""E3: ECMP hash collisions for synchronous collectives (balls into bins).

Compares per-flow ECMP, m sub-flows (QPs) per connection and per-packet
spraying with the analytic max-load distribution and Monte Carlo, also with
uplinks faster than the NICs, and writes CSV/JSON results plus the figure
``fig_e3_ecmp``.

Example::

    python scripts/run_e3_ecmp.py            # full run (~15 s on 16 cores)
    python scripts/run_e3_ecmp.py --plot-only
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from netai.sim import ecmp as E  # noqa: E402

KiB, MiB = 1 << 10, 1 << 20
ANALYTIC_MAX_BALLS = 4096          # analytic max-load distribution up to N*m balls


def _nan_to_none(obj):
    if isinstance(obj, dict):
        return {k: _nan_to_none(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_nan_to_none(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return None if not math.isfinite(float(obj)) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def _job(job):
    """One point: Monte Carlo always, analytic when tractable."""
    group, n, k, speed, scheme, m, trials, seed = job
    rec = dict(group=group, n_flows=n, k_links=k, speed=speed, scheme=scheme, m_sub=m, trials=trials)
    mc = E.monte_carlo(n, k, m, trials, seed=seed, speed=speed)
    rec.update({f"mc_{key}": val for key, val in mc.items()})
    if n * m <= ANALYTIC_MAX_BALLS:
        rec["an_mean_eta"] = E.expected_efficiency(n, k, m, speed)
        rec["an_p01_eta"] = E.efficiency_quantile(n, k, m, 0.01, speed)
        rec["an_mean_max_load"] = E.expected_max_load(n * m, k) / m
    else:
        rec["an_mean_eta"] = rec["an_p01_eta"] = rec["an_mean_max_load"] = float("nan")
    rec["p_any_shared"] = E.collision_prob(n, k) if m == 1 else float("nan")
    # best available estimate: analytic if present, else Monte Carlo
    rec["mean_eta"] = rec["an_mean_eta"] if math.isfinite(rec["an_mean_eta"]) else rec["mc_mean_eta"]
    rec["p01_eta"] = rec["an_p01_eta"] if math.isfinite(rec["an_p01_eta"]) else rec["mc_p01_eta"]
    return rec


def build_jobs(args):
    m_spray = args.spray_bytes // args.mtu
    schemes = [("ecmp", 1)] + [(f"qp{m}", m) for m in args.subflows] + [("spray", m_spray)]
    jobs = []

    def add(group, n, k, speed, name, m):
        trials = args.trials if n * m <= ANALYTIC_MAX_BALLS else args.trials_large
        jobs.append((group, n, k, speed, name, m, trials, args.seed * 10_000 + len(jobs)))

    for n in args.nk:                                   # (a) N = K, uplink = NIC rate
        for name, m in schemes:
            add("n_eq_k", n, n, 1.0, name, m)
        add("n_eq_k_r2", n, n, 2.0, "ecmp", 1)          # per-flow ECMP, uplinks 2x NIC rate
    n0 = args.sweep_n                                   # (b) sub-flow sweep at N = K = n0
    for speed in (1.0, 2.0):
        for m in args.sweep_m:
            add("m_sweep", n0, n0, speed, "spray" if m == m_spray else f"m{m}", m)
    for m in [1] + list(args.subflows):                 # 2x capacity as 2x as many links
        add("double_links", n0, 2 * n0, 1.0, f"m{m}", m)
    add("bond", 16, 2, 1.0, "ecmp", 1)                  # E1: 16 TCP connections, 2-member bond
    add("bond", 1, 2, 1.0, "ecmp", 1)
    return jobs, m_spray


def run(args):
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    jobs, m_spray = build_jobs(args)
    t0 = time.time()
    # heaviest analytic jobs first
    order = sorted(range(len(jobs)), key=lambda i: -min(jobs[i][1] * jobs[i][5], ANALYTIC_MAX_BALLS))
    with ProcessPoolExecutor(args.jobs) as ex:
        res = list(ex.map(_job, [jobs[i] for i in order]))
    df = pd.DataFrame([r for _, r in sorted(zip(order, res))])
    df.to_csv(out / "ecmp_results.csv", index=False)

    rows = []                                           # max-load distribution, per-flow ECMP, N = K
    for n in args.nk:
        pmf = E.max_load_pmf(n, n)
        for c, pr in enumerate(pmf):
            if pr > 1e-9:
                rows.append(dict(n_flows=n, k_links=n, max_load=c, prob=pr, eta=1.0 / max(c, 1)))
    pd.DataFrame(rows).to_csv(out / "max_load_pmf.csv", index=False)

    summary = summarise(df, args, m_spray)
    summary["runtime_s"] = round(time.time() - t0, 1)
    (out / "summary.json").write_text(json.dumps(_nan_to_none(summary), indent=2, ensure_ascii=False))
    figure(df, args, m_spray)
    print(f"{len(jobs)} points in {time.time() - t0:.1f} s -> {out}")
    return summary


def _row(df, **kw):
    sel = np.ones(len(df), dtype=bool)
    for k, v in kw.items():
        sel &= (df[k] == v).to_numpy()
    hit = df[sel]
    if len(hit) != 1:
        raise KeyError(f"{kw}: {len(hit)} rows")
    return hit.iloc[0]


def summarise(df, args, m_spray):
    s = {"model": {
        "metric": "eta = max(1, N/(K r)) / max(1, C/(m r)); C = max sub-flows on one uplink; "
                  "r = uplink rate / NIC rate; a synchronous collective waits for its slowest flow",
        "hash": "each sub-flow independently uniform over the K uplinks (ideal random hash)",
        "spray": f"per-packet random spraying = {m_spray} sub-flows "
                 f"({args.spray_bytes} B flow / {args.mtu} B MTU)",
        "analytic": f"exact max-load distribution (Poissonisation) when N*m <= {ANALYTIC_MAX_BALLS}",
        "trials": args.trials, "trials_large": args.trials_large, "seed": args.seed}}
    both = df[np.isfinite(df.an_mean_eta)]
    diff = np.abs(both.an_mean_eta - both.mc_mean_eta)
    var = both.mc_se_eta > 0                     # MC points where eta actually varied
    z = diff[var] / both.mc_se_eta[var]
    s["validation"] = {
        "points_compared": int(len(both)),
        "max_abs_diff_mean_eta_analytic_vs_mc": float(diff.max()),
        "max_z_mean_eta": float(z.max()),
        "points_with_z_gt_3": int((z > 3).sum()),
        # all MC trials gave eta = 1 while the analytic value is a hair below 1
        # (the rare bad hash was never drawn); the z-score is undefined there
        "degenerate_points_mc_se_0": int((~var).sum()),
        "max_abs_diff_degenerate": float(diff[~var].max()) if (~var).any() else 0.0,
    }
    head = {}
    for n in args.nk:
        e = _row(df, group="n_eq_k", n_flows=n, scheme="ecmp")
        rec = {"ecmp_mean_eta": e.mean_eta, "ecmp_p01_eta": e.p01_eta,
               "ecmp_mean_max_load": e.an_mean_max_load, "p_any_link_ge2_flows": e.p_any_shared}
        for m in args.subflows:
            rec[f"qp{m}_mean_eta"] = _row(df, group="n_eq_k", n_flows=n, scheme=f"qp{m}").mean_eta
        sp = _row(df, group="n_eq_k", n_flows=n, scheme="spray")
        rec["spray_mean_eta_mc"], rec["spray_p01_eta_mc"] = sp.mc_mean_eta, sp.mc_p01_eta
        rec["ecmp_uplink2x_mean_eta"] = _row(df, group="n_eq_k_r2", n_flows=n).mean_eta
        head[f"N=K={n}"] = rec
    s["headline"] = head
    g = df[df.group == "m_sweep"].sort_values(["speed", "m_sub"])
    s["m_sweep"] = {f"r={sp:g}": {int(r.m_sub): {"mean_eta": r.mean_eta, "p01_eta": r.p01_eta}
                                  for _, r in h.iterrows()} for sp, h in g.groupby("speed")}
    n0 = args.sweep_n
    s["double_capacity_N16"] = {
        f"m={m}": {"baseline_K=N_r=1": _row(df, group="m_sweep", speed=1.0, m_sub=m).mean_eta,
                   "2x_links_K=2N_r=1": _row(df, group="double_links", m_sub=m).mean_eta,
                   "2x_speed_K=N_r=2": _row(df, group="m_sweep", speed=2.0, m_sub=m).mean_eta}
        for m in [1] + list(args.subflows)}
    s["double_capacity_N16"]["N"] = n0
    b16 = _row(df, group="bond", n_flows=16)
    s["bond_e1"] = {
        "random_5tuple_hash_16flows_2links_mean_eta": b16.mean_eta,
        "random_5tuple_hash_16flows_2links_p01_eta": b16.p01_eta,
        "layer2+3_hash_same_host_pair_eta": 0.5,
        "e1_measured_GBps": {"1_tcp_conn": 2.90, "16_tcp_conn": 1.73},
    }
    return s


# --------------------------------------------------------------------------
def figure(df, args, m_spray):
    from netai.plot import style
    style.apply()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    green_dd = "#385723"
    sch = [("ecmp", style.ORANGE_D, "o", "逐流 ECMP")]
    shades = [style.GREEN_S, style.GREEN_D, green_dd]
    for i, m in enumerate(args.subflows):
        sch.append((f"qp{m}", shades[min(i, 2)], "s", f"每连接 {m} 条子流"))
    sch.append(("spray", style.BLUE_D, "D", "逐包喷洒（随机）"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(style.FULL_W, 2.6),
                                   gridspec_kw=dict(wspace=0.30, width_ratios=[1.1, 1]))
    # ---- (a) N = K -----------------------------------------------------------
    g = df[df.group == "n_eq_k"]
    ax1.plot([args.nk[0] / 1.25, args.nk[-1] * 1.12], [1.0, 1.0], color=style.GREY_S, lw=0.9, ls="--",
             zorder=1)
    ax1.text(args.nk[0], 1.02, "理想：各链路负载相同", color=style.GREY_D, fontsize=8.1, va="bottom")
    nmax = args.nk[-1]
    for name, col, mk, lab in sch:
        h = g[g.scheme == name].sort_values("n_flows")
        ax1.plot(h.n_flows, h.mean_eta, color=col, lw=1.3, zorder=3)
        ax1.plot(h.n_flows, h.mc_mean_eta, ls="none", marker=mk, ms=3.4, mfc="white", mec=col,
                 mew=0.9, zorder=4)
        y = float(h.mean_eta.iloc[-1])
        ax1.text(nmax * 1.18, y, f"{lab}  {y:.2f}", color=col, fontsize=8.1, va="center", ha="left")
    h8 = g[(g.scheme == "ecmp") & (g.n_flows == 8)]
    if len(h8):
        v = float(h8.mean_eta.iloc[0])
        ax1.annotate(f"N = K = 8：{v:.2f}", (8, v), xytext=(0, -30), textcoords="offset points",
                     ha="center", va="top", fontsize=8.1, color=style.ORANGE_D,
                     arrowprops=dict(arrowstyle="-", color=style.ORANGE_D, lw=0.6, shrinkA=0, shrinkB=2))
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(args.nk)
    ax1.set_xticklabels([str(n) for n in args.nk])
    ax1.minorticks_off()
    ax1.set_xlim(args.nk[0] / 1.25, nmax * 12)
    ax1.spines["bottom"].set_bounds(args.nk[0] / 1.25, nmax * 1.25)
    ax1.set_ylim(0, 1.1)
    ax1.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_xlabel("流数 N = 等价上行链路数 K", x=0.36)
    ax1.set_ylabel("有效带宽比例 η（期望）")
    ax1.legend(handles=[Line2D([], [], color=style.GREY_D, lw=1.3, label="解析（球入箱）"),
                        Line2D([], [], ls="none", marker="o", ms=3.4, mfc="white", mec=style.GREY_D,
                               mew=0.9, label="蒙特卡洛")],
               loc="lower left", bbox_to_anchor=(0.36, 0.0), fontsize=8.1, handlelength=1.6,
               borderaxespad=0.2)
    style.panel_label(ax1, "(a)", x=-0.12, y=1.01)

    # ---- (b) sub-flow sweep at N = K -----------------------------------------
    g = df[df.group == "m_sweep"]
    n0 = args.sweep_n
    ax2.axhline(1.0, color=style.GREY_S, lw=0.9, ls="--", zorder=1)
    ax2.axvspan(16 / 1.18, 16 * 1.18, color=style.GREY_P, lw=0, zorder=0)
    ax2.text(16 * 1.25, 0.02, "Meta / Llama 3：每对 GPU 16 个 QP", fontsize=8.1, color=style.MUTED,
             ha="left", va="bottom", linespacing=1.05)
    fam = [(1.0, green_dd, "上行速率 = 网卡速率"), (2.0, style.PURPLE_D, "上行速率 = 2 × 网卡速率（MegaScale）")]
    for speed, col, lab in fam:
        h = g[g.speed == speed].sort_values("m_sub")
        ax2.plot(h.m_sub, h.mean_eta, color=col, lw=1.3, marker="s", ms=2.6, zorder=3)
        ax2.plot(h.m_sub, h.p01_eta, color=col, lw=0.8, ls=(0, (3.2, 1.6)), zorder=2)
    # tie the ends to panel (a): per-flow ECMP (orange) and per-packet spraying (blue)
    for speed in (1.0, 2.0):
        h = g[g.speed == speed].sort_values("m_sub")
        ax2.plot(h.m_sub.iloc[0], h.mean_eta.iloc[0], marker="o", ms=4.2, color=style.ORANGE_D, zorder=5)
    hs = g[(g.speed == 1.0)].sort_values("m_sub")
    ax2.plot(hs.m_sub.iloc[-1], hs.mean_eta.iloc[-1], marker="D", ms=3.8, color=style.BLUE_D, zorder=5)
    knock = dict(bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none"), zorder=6)
    r1 = g[g.speed == 1.0].set_index("m_sub")
    r2 = g[g.speed == 2.0].set_index("m_sub")
    ax2.annotate(f"{r1.loc[1, 'mean_eta']:.2f}", (1, r1.loc[1, "mean_eta"]), xytext=(5, -2),
                 textcoords="offset points", fontsize=8.1, color=green_dd, va="top", **knock)
    ax2.annotate(f"{r2.loc[1, 'mean_eta']:.2f}", (1, r2.loc[1, "mean_eta"]), xytext=(5, 1),
                 textcoords="offset points", fontsize=8.1, color=style.PURPLE_D, va="bottom", **knock)
    ax2.annotate(f"{r1.loc[16, 'mean_eta']:.2f}", (16, r1.loc[16, "mean_eta"]), xytext=(6, -1),
                 textcoords="offset points", fontsize=8.1, color=green_dd, ha="left", va="center", **knock)
    ax2.text(40, 0.60, fam[0][2], color=green_dd, fontsize=8.1, ha="left", va="top")
    ax2.text(12, 1.025, fam[1][2], color=style.PURPLE_D, fontsize=8.1, ha="left", va="bottom")
    ax2.annotate(f"逐包 {r1.loc[m_spray, 'mean_eta']:.2f}", (m_spray, r1.loc[m_spray, "mean_eta"]),
                 xytext=(0, -18), textcoords="offset points", fontsize=8.1, color=style.BLUE_D,
                 ha="right", va="top")
    leg = [Line2D([], [], color=style.GREY_D, lw=1.3, label="期望"),
            Line2D([], [], color=style.GREY_D, lw=0.8, ls=(0, (3.2, 1.6)), label="最差 1%")]
    ax2.legend(handles=leg, loc="lower right", bbox_to_anchor=(1.0, 0.10), fontsize=8.1,
               handlelength=1.8, labelspacing=0.25, borderaxespad=0.2)
    ax2.set_xscale("log", base=2)
    ticks = [1, 4, 16, 64, 256, 1024, 4096, 16384]
    ax2.set_xticks(ticks)
    ax2.set_xticklabels(["1", "4", "16", "64", "256", "1K", "4K", "16K"])
    ax2.minorticks_off()
    ax2.set_xlim(0.75, m_spray * 1.4)
    ax2.set_ylim(0, 1.12)
    ax2.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_xlabel(f"每条流拆成的子流数 m（N = K = {n0}）")
    ax2.set_ylabel("有效带宽比例 η")
    style.panel_label(ax2, "(b)", x=-0.12, y=1.01)
    stem = ROOT / "figures" / "fig_e3_ecmp"
    style.save(fig, stem)
    print("figure:", stem)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nk", type=int, nargs="+", default=[4, 8, 16, 32, 64, 128], help="N = K values")
    ap.add_argument("--subflows", type=int, nargs="+", default=[4, 16], help="sub-flows (QPs) per connection")
    ap.add_argument("--sweep-n", type=int, default=16, help="N = K used in the sub-flow sweep")
    ap.add_argument("--sweep-m", type=int, nargs="+",
                    default=[1, 2, 4, 8, 16, 32, 64, 128, 256, 1024, 4096, 16384])
    ap.add_argument("--spray-bytes", type=int, default=64 * MiB, help="flow size for per-packet spraying")
    ap.add_argument("--mtu", type=int, default=4 * KiB)
    ap.add_argument("--trials", type=int, default=200_000, help="Monte Carlo trials (analytic points)")
    ap.add_argument("--trials-large", type=int, default=20_000, help="trials when N*m is large")
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="data/results/e3_ecmp")
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args(argv)
    if args.spray_bytes // args.mtu not in args.sweep_m:
        args.sweep_m = sorted(set(args.sweep_m) | {args.spray_bytes // args.mtu})
    if args.plot_only:
        figure(pd.read_csv(ROOT / args.out / "ecmp_results.csv"), args, args.spray_bytes // args.mtu)
        return None
    return run(args)


if __name__ == "__main__":
    main()
