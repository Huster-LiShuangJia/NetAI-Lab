#!/usr/bin/env python
"""E2: reliable transport under random loss -- go-back-N (RoCE) vs selective repeat.

Runs the steady-state goodput sweep and the message-completion-time sweep of
:mod:`netai.sim.transport`, compares them with the textbook formulas and
writes CSV/JSON results plus the figure ``fig_e2_loss``.

Example::

    python scripts/run_e2_transport.py            # full run (< 1 min on 16 cores)
    python scripts/run_e2_transport.py --quick    # smoke test (~20 s)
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

from netai.sim import transport as T  # noqa: E402

MiB = 1 << 20


def _nan_to_none(obj):
    """Recursively replace float NaN/inf by None so the JSON stays standard."""
    if isinstance(obj, dict):
        return {k: _nan_to_none(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_nan_to_none(v) for v in obj]
    if isinstance(obj, (float, np.floating)) and not math.isfinite(float(obj)):
        return None
    return obj


# --------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------
def steady_configs(args):
    """(rate_gbps, rtt_us, rto_us) triples of the steady-state sweep."""
    cfg = []
    for rate in args.rates:
        for rtt in args.rtts:
            for rto in args.rtos:
                if rto > rtt:
                    cfg.append((rate, rtt, rto))
        if args.wan_rtt > 0:
            cfg.append((rate, args.wan_rtt, args.wan_rto))
    return cfg


def _steady_job(job):
    rate, rtt, rto, proto, mode, p, seed, n_events, header = job
    link = T.Link(rate, rtt, rto, header_bytes=header)
    g, se, tmo = T.steady_goodput(proto, link, p, seed=seed, mode=mode, n_events=n_events)
    return dict(rate_gbps=rate, rtt_us=rtt, rto_us=rto, proto=proto, mode=mode, p=p,
                goodput=g, goodput_se=se, timeouts_per_loss_event=tmo,
                rtt_slots=link.rtt_slots, a=link.a, R=link.R, rto_slots=link.rto_slots,
                stallings=float(T.stallings_gbn(p, link.a) if proto == "gbn" else T.stallings_sr(p, link.a)),
                renewal=float(T.renewal_gbn(p, link.R, link.rto_slots, mode) if proto == "gbn" else T.renewal_sr(p)))


def _mct_job(job):
    rate, rtt, rto, proto, mode, p, size, trials, seed, header = job
    link = T.Link(rate, rtt, rto, header_bytes=header)
    mct, tmo = T.message_completion(proto, link, size, p, trials, seed=seed, mode=mode)
    ideal = link.ideal_mct(size)
    return dict(rate_gbps=rate, rtt_us=rtt, rto_us=rto, proto=proto, mode=mode, p=p,
                size_bytes=size, trials=trials, ideal_us=ideal * 1e6,
                mean_us=mct.mean() * 1e6, p50_us=np.percentile(mct, 50) * 1e6,
                p99_us=np.percentile(mct, 99) * 1e6, max_us=mct.max() * 1e6,
                mean_slowdown=mct.mean() / ideal, p99_slowdown=np.percentile(mct, 99) / ideal,
                frac_with_timeout=float(np.mean(tmo > 0)), mean_timeouts=float(tmo.mean()))


def _jsonable(o):
    """JSON fallback for numpy scalars."""
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    raise TypeError(type(o))


def _seed(*parts):
    """Deterministic per-job seed from the job description."""
    s = 0
    for x in parts:
        for ch in repr(x):
            s = (s * 1_000_003 + ord(ch)) % (2 ** 63)
    return s


def run(args):
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    ps = np.logspace(math.log10(args.p_min), math.log10(args.p_max), args.n_p)
    ps = [float(f"{p:.4g}") for p in ps]
    protos = [("gbn", "roce"), ("gbn", "textbook"), ("sr", "roce")]

    t0 = time.time()
    jobs = []
    for rate, rtt, rto in steady_configs(args):
        for proto, mode in protos:
            for p in ps:
                jobs.append((rate, rtt, rto, proto, mode, p,
                             _seed(args.seed, "steady", rate, rtt, rto, proto, mode, p),
                             args.n_events, args.header_bytes))
    with ProcessPoolExecutor(args.jobs) as ex:
        steady = pd.DataFrame(list(ex.map(_steady_job, jobs, chunksize=4)))
    steady.to_csv(out / "steady_goodput.csv", index=False)
    t1 = time.time()
    print(f"steady sweep: {len(jobs)} points in {t1 - t0:.1f} s")

    mjobs = []
    for rate in args.rates:
        for rtt in args.rtts:
            for rto in args.rtos:
                if rto <= rtt:
                    continue
                for proto, mode in [("gbn", "roce"), ("sr", "roce")]:
                    for size_mib, trials in zip(args.sizes_mib, args.trials):
                        for p in args.mct_ps:
                            mjobs.append((rate, rtt, rto, proto, mode, p, int(size_mib * MiB), trials,
                                          _seed(args.seed, "mct", rate, rtt, rto, proto, p, size_mib),
                                          args.header_bytes))
    # longest jobs first for better load balance
    mjobs.sort(key=lambda j: -(j[6] * (j[5] + 1e-4)))
    with ProcessPoolExecutor(args.jobs) as ex:
        mct = pd.DataFrame(list(ex.map(_mct_job, mjobs)))
    mct = mct.sort_values(["rate_gbps", "rtt_us", "rto_us", "proto", "size_bytes", "p"])
    mct.to_csv(out / "message_completion.csv", index=False)
    t2 = time.time()
    print(f"completion sweep: {len(mjobs)} points in {t2 - t1:.1f} s")

    summary = summarise(steady, mct, args)
    summary["runtime_s"] = round(t2 - t0, 1)
    (out / "summary.json").write_text(json.dumps(_nan_to_none(summary), indent=2, ensure_ascii=False,
                                                     default=_jsonable, allow_nan=False))
    figure(steady, mct, args, summary)
    print(f"total {time.time() - t0:.1f} s; results in {out}")
    return summary


# --------------------------------------------------------------------------
# summary
# --------------------------------------------------------------------------
def summarise(steady, mct, args):
    s = {"model": {
        "mtu_payload_bytes": 4096, "header_bytes_counted": args.header_bytes,
        "feedback": "ACK/NAK/SACK lossless, zero size",
        "loss": "i.i.d. Bernoulli on every data-packet transmission",
        "window": "unlimited (W >= 2a+1)",
        "gbn_roce": "one NAK per sequence error (Linux rxe check_psn); lost retransmission waits for RTO",
        "gbn_textbook": "receiver NAKs again in every go-back round",
        "sr": "per-transmission sequence numbers, loss detected one RTT after a later arrival",
        "n_events": args.n_events, "seed": args.seed}}
    rows = []
    for (rate, rtt, rto), g in steady.groupby(["rate_gbps", "rtt_us", "rto_us"]):
        rec = {"rate_gbps": rate, "rtt_us": rtt, "rto_us": rto,
               "rtt_slots": float(g.rtt_slots.iloc[0]), "a": float(g.a.iloc[0])}
        for (proto, mode), h in g.groupby(["proto", "mode"]):
            h = h.sort_values("p")
            key = proto if proto == "sr" else f"gbn_{mode}"
            rec[f"{key}_p50"] = T.threshold_crossing(h.p, h.goodput, 0.5)
            rec[f"{key}_p90"] = T.threshold_crossing(h.p, h.goodput, 0.9)
            rec[f"{key}_max_rel_err_vs_renewal"] = float(np.max(np.abs(h.goodput / h.renewal - 1)))
            rec[f"{key}_max_abs_err_vs_stallings"] = float(np.max(np.abs(h.goodput - h.stallings)))
            for p in (1e-4, 1e-3, 1e-2, 1e-1):
                hit = h[np.isclose(h.p, p)]
                if len(hit):
                    rec[f"{key}_goodput_at_{p:g}"] = float(hit.goodput.iloc[0])
        # Stallings threshold: (1-p)/(1+2ap) = 0.5  ->  p = 1/(2+2a)
        rec["stallings_gbn_p50"] = 1.0 / (2.0 + 2.0 * rec["a"])
        rows.append(rec)
    s["steady"] = rows
    s["mct"] = mct.to_dict(orient="records")
    return s


# --------------------------------------------------------------------------
# figure
# --------------------------------------------------------------------------
def _fmt_p(p):
    e = int(math.floor(math.log10(p)))
    m = p / 10 ** e
    return f"{m:.1f}×10$^{{{e}}}$"


def figure(steady, mct, args, summary):
    from netai.plot import style
    style.apply()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(style.FULL_W, 2.75),
                                   gridspec_kw=dict(wspace=0.28, width_ratios=[1.3, 1]))
    # ---- (a) steady-state goodput ------------------------------------------
    # GBN = orange family (STYLE.md); darker tone = larger bandwidth-delay
    # product; the cross-datacenter RTT is a separate class (purple).
    rto_a = args.fig_rto
    brown = "#843c0c"   # Office orange, darker 50 %
    sel = [(100, 5, rto_a, style.ORANGE_S, "o", "100G·5 µs", (1.0, 1.12), "left"),
           (400, 5, rto_a, style.ORANGE_D, "s", "400G·5 µs", (1.0, 1.12), "left"),
           (400, 20, rto_a, brown, "^", "400G·20 µs", (1.0, 1.12), "left")]
    if args.wan_rtt > 0:
        sel.append((400, args.wan_rtt, args.wan_rto, style.PURPLE_D, "D",
                    f"400G·{args.wan_rtt / 1000:g} ms", (1.0, 1.12), "left"))
    pp = np.logspace(math.log10(args.p_min), math.log10(args.p_max), 200)
    g_sr = steady[(steady.proto == "sr") & (steady.rate_gbps == 400) & (steady.rtt_us == 5)
                  & (steady.rto_us == rto_a)].sort_values("p")
    ax1.axhline(0.5, color=style.GREY_S, lw=0.6, ls=":", zorder=0)
    ax1.plot(pp, T.stallings_sr(pp, 0), color=style.GREY_S, lw=0.8, ls="--", zorder=1)
    ax1.plot(g_sr.p, g_sr.goodput, color=style.BLUE_D, marker="o", ms=2.2, lw=1.3, zorder=3)
    ax1.text(2e-6, 1.035, "SR（所有线速、RTT 重合，= 1−p）", color=style.BLUE_D, fontsize=8.4,
             ha="left", va="bottom")
    cfg_handles = []
    for rate, rtt, rto, col, mk, lab, _, _ in sel:
        h = steady[(steady.proto == "gbn") & (steady["mode"] == "roce") & (steady.rate_gbps == rate)
                   & (steady.rtt_us == rtt) & (steady.rto_us == rto)].sort_values("p")
        if h.empty:
            continue
        a = float(h.a.iloc[0])
        ax1.plot(pp, T.stallings_gbn(pp, a), color=style.GREY_S, lw=0.8, ls="--", zorder=1)
        ax1.plot(h.p, h.goodput, color=col, marker=mk, ms=2.2, lw=1.2, zorder=3)
        pc = T.threshold_crossing(h.p, h.goodput, 0.5)
        if not math.isnan(pc):
            ax1.plot([pc], [0.5], marker="o", ms=4.4, mfc="white", mec=col, mew=1.1, zorder=4)
        cfg_handles.append(Line2D([], [], color=col, marker=mk, ms=2.4, lw=1.2,
                                  label=f"{lab}   {_fmt_p(pc)}"))
    ax1.legend(handles=cfg_handles, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=1,
               handlelength=1.3, handletextpad=0.5, labelspacing=0.25, columnspacing=0.9, borderaxespad=0.0,
               fontsize=8.2)
    ax1.text(1.25e-6, 0.03, "灰虚线：教材公式\n○：有效吞吐降到 50%，\n    对应丢包率见图例",
             fontsize=8.1, color=style.MUTED, ha="left", va="bottom", linespacing=1.15,
             bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.92), zorder=5)
    ax1.set_xscale("log")
    ax1.set_xlim(args.p_min * 0.7, args.p_max * 1.4)
    ax1.set_ylim(0, 1.12)
    ax1.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax1.set_xlabel("数据包丢失率 p")
    ax1.set_ylabel("归一化有效吞吐（稳态）")
    style.panel_label(ax1, "(a)", x=-0.13, y=1.01)

    # ---- (b) message completion time ---------------------------------------
    size = int(args.fig_size_mib * MiB)
    rate, rtt = 400, 5
    lines = [("gbn", 100, style.ORANGE_D, "s", "GBN，RTO 100 µs"),
             ("gbn", 1000, style.ORANGE_S, "s", "GBN，RTO 1 ms"),
             ("sr", 100, style.BLUE_D, "o", "SR，RTO 100 µs"),
             ("sr", 1000, style.BLUE_S, "o", "SR，RTO 1 ms")]
    ideal = None
    handles = []
    end_vals = []
    for proto, rto, col, mk, lab in lines:
        h = mct[(mct.proto == proto) & (mct.rate_gbps == rate) & (mct.rtt_us == rtt)
                & (mct.rto_us == rto) & (mct.size_bytes == size)].sort_values("p")
        if h.empty:
            continue
        ideal = float(h.ideal_us.iloc[0])
        ax2.plot(h.p, h.mean_slowdown, color=col, marker=mk, ms=2.4, lw=1.3, zorder=3)
        ax2.plot(h.p, h.p99_slowdown, color=col, ls=(0, (3.2, 1.6)), lw=0.8, marker=mk, ms=2.6,
                 mfc="white", mec=col, mew=0.7, zorder=2)
        handles.append(Line2D([], [], color=col, marker=mk, ms=2.4, lw=1.3, label=lab))
        end_vals.append((float(h.mean_slowdown.iloc[-1]), col))
    for v, col in end_vals:
        ax2.text(args.p_max * 1.3, v, f"{v:.3g}×" if v < 10 else f"{v:.0f}×", color=col,
                 fontsize=8.2, va="center", ha="left")
    handles += [Line2D([], [], color=style.GREY_D, lw=1.3, marker="o", ms=2.4, label="均值"),
                Line2D([], [], color=style.GREY_D, lw=0.8, ls=(0, (3.2, 1.6)), marker="o", ms=2.6,
                       mfc="white", mec=style.GREY_D, mew=0.7, label="P99")]
    ax2.legend(handles=handles, loc="upper left", ncol=1, handlelength=2.0, labelspacing=0.25,
               borderaxespad=0.2, fontsize=8.2)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(args.p_min * 0.7, args.p_max * 1.4)
    ax2.set_ylim(0.9, 600)
    ax2.set_xlabel("数据包丢失率 p")
    ax2.set_ylabel("消息完成时间 / 无丢包完成时间")
    if ideal is not None:
        ax2.text(0.03, 0.42, f"{args.fig_size_mib:g} MiB 消息\n400 Gb/s，RTT 5 µs\n无丢包 {ideal:.1f} µs",
                 transform=ax2.transAxes, ha="left", va="top", fontsize=8.1, color=style.MUTED)
    style.panel_label(ax2, "(b)", x=-0.13, y=1.01)
    stem = ROOT / "figures" / "fig_e2_loss"
    style.save(fig, stem)
    print("figure:", stem)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rates", type=float, nargs="+", default=[100, 400], help="line rates (Gb/s)")
    ap.add_argument("--rtts", type=float, nargs="+", default=[5, 20], help="datacenter base RTTs (us)")
    ap.add_argument("--rtos", type=float, nargs="+", default=[100, 1000], help="RTO values (us)")
    ap.add_argument("--wan-rtt", type=float, default=1000, help="cross-datacenter RTT (us); 0 = skip")
    ap.add_argument("--wan-rto", type=float, default=4000, help="RTO used with the cross-DC RTT (us)")
    ap.add_argument("--header-bytes", type=int, default=0, help="per-packet header bytes counted on the wire")
    ap.add_argument("--p-min", type=float, default=1e-6)
    ap.add_argument("--p-max", type=float, default=1e-1)
    ap.add_argument("--n-p", type=int, default=21, help="loss rates in the steady sweep (log-spaced)")
    ap.add_argument("--n-events", type=int, default=200_000, help="loss events per steady-state point")
    ap.add_argument("--mct-ps", type=float, nargs="+",
                    default=[1e-6, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1])
    ap.add_argument("--sizes-mib", type=float, nargs="+", default=[4, 64])
    ap.add_argument("--trials", type=int, nargs="+", default=[20_000, 4000], help="trials per message size")
    ap.add_argument("--fig-rto", type=float, default=100, help="RTO shown in panel (a) (us)")
    ap.add_argument("--fig-size-mib", type=float, default=4, help="message size in panel (b)")
    ap.add_argument("--jobs", type=int, default=16, help="worker processes (CPU)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="data/results/e2_transport")
    ap.add_argument("--quick", action="store_true", help="small smoke-test run")
    ap.add_argument("--plot-only", action="store_true", help="redraw the figure from saved CSVs")
    args = ap.parse_args(argv)
    if args.quick:
        args.n_events, args.n_p, args.trials = 4000, 11, [400, 100]
        args.out = args.out.rstrip("/") + "_quick"
    if len(args.trials) != len(args.sizes_mib):
        ap.error("--trials needs one value per --sizes-mib entry")
    if args.plot_only:
        out = ROOT / args.out
        summary = json.loads((out / "summary.json").read_text())
        figure(pd.read_csv(out / "steady_goodput.csv"), pd.read_csv(out / "message_completion.csv"),
               args, summary)
        return summary
    return run(args)


if __name__ == "__main__":
    main()
