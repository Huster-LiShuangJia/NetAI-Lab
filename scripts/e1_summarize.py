#!/usr/bin/env python3
"""Summarise E1 measurements: alpha-beta fit per path + a compact table.

Reads every ``data/raw/*.csv`` written by ``netai.bench.collective_bench`` and
the perftest logs, and writes

* ``data/raw/alpha_beta.json``  -- per label/op: alpha_us (small-message time),
  fitted alpha/beta on large messages, asymptotic busbw, n_ranks;
* ``data/results/e1/summary.csv`` -- the table used in the report.

The latency term ``alpha_us`` is the median time of messages <= 1 KiB (where
bandwidth is irrelevant). The bandwidth term is a least-squares fit of
``t = a + S / B`` over messages >= 64 MiB, using the bytes that each rank
actually moves per collective (busbw convention of nccl-tests).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]


def fit_path(df: pd.DataFrame) -> dict:
    small = df[df.size_bytes <= 1024]
    big = df[df.size_bytes >= 64 * 2**20]
    # bus bytes per collective = busbw * time (independent of op)
    bus_bytes = (big.busbw_GBps * 1e9) * (big.time_us * 1e-6)
    A = np.vstack([np.ones(len(big)), bus_bytes]).T
    coef, *_ = np.linalg.lstsq(A, big.time_us.to_numpy() * 1e-6, rcond=None)
    a, inv_b = coef
    return {
        "n_ranks": int(df.nranks.iloc[0]),
        "alpha_us": float(small.time_us.median()),
        "fit_alpha_us": float(a * 1e6),
        "fit_busbw_GBps": float(1.0 / inv_b / 1e9) if inv_b > 0 else None,
        "busbw_1GiB_GBps": float(df.loc[(df.size_bytes - 2**30).abs().idxmin(), "busbw_GBps"]),
        "busbw_max_GBps": float(df.busbw_GBps.max()),
        "half_peak_size_bytes": int(df[df.busbw_GBps >= 0.5 * df.busbw_GBps.max()].size_bytes.min()),
    }


def parse_perftest(log: Path) -> dict:
    """Return {'lat_us': typical, 'lat_p999_us': ...} or {'bw': {bytes: Gbps}}."""
    text = log.read_text(errors="ignore")
    out = {}
    m = re.search(r"#bytes\s+#iterations\s+t_min.*\n\s*(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", text)
    if m:
        out.update(size=int(m.group(1)), lat_min_us=float(m.group(3)), lat_typical_us=float(m.group(5)),
                   lat_avg_us=float(m.group(6)), lat_p99_us=float(m.group(8)), lat_p999_us=float(m.group(9)))
    bw = {}
    for line in text.splitlines():
        p = line.split()
        if len(p) == 5 and p[0].isdigit() and p[1].isdigit():
            try:
                bw[int(p[0])] = float(p[3])
            except ValueError:
                pass
    if bw:
        out["bw_avg_Gbps"] = bw
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(REPO / "data/raw"))
    ap.add_argument("--out", default=str(REPO / "data/results/e1"))
    args = ap.parse_args()
    raw, out = Path(args.raw), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    result, rows = {}, []
    for csv in sorted(raw.glob("*.csv")):
        df = pd.read_csv(csv)
        key = csv.stem
        r = fit_path(df)
        result[key] = r
        rows.append({"path": key, **{k: r[k] for k in ("n_ranks", "alpha_us", "busbw_1GiB_GBps",
                                                       "fit_busbw_GBps", "half_peak_size_bytes")}})
    perf = {}
    for log in sorted((raw / "logs").glob("perftest_*.log")):
        perf[log.stem] = parse_perftest(log)
    result["_perftest"] = perf
    result["_notes"] = ("alpha_us = median time of messages <= 1 KiB; fit_* = least squares t = a + bus_bytes/B "
                        "over messages >= 64 MiB; busbw follows nccl-tests (all_reduce x2(n-1)/n).")
    (raw / "alpha_beta.json").write_text(json.dumps(result, indent=2))
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False, float_format="%.3f")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    for k, v in perf.items():
        short = {kk: vv for kk, vv in v.items() if kk != "bw_avg_Gbps"}
        if "bw_avg_Gbps" in v:
            bw = v["bw_avg_Gbps"]
            short["bw_Gbps@64K/1M/8M"] = [bw.get(65536), bw.get(1048576), bw.get(8388608)]
        print(k, short)


if __name__ == "__main__":
    main()
