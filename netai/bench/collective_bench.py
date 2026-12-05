#!/usr/bin/env python3
"""Collective-communication benchmark: NCCL through ``torch.distributed``.

The metrics follow NVIDIA nccl-tests (doc/PERFORMANCE.md), so results can be
compared with published numbers:

* ``size``   -- bytes per rank for all_reduce and all_to_all; total output
  bytes for all_gather; total input bytes for reduce_scatter.
* ``time``   -- mean time of one collective within a trial (max over ranks);
  the median over ``--trials`` trials is reported, min/max are kept.
* ``algbw``  -- size / time, in GB/s (1 GB = 1e9 B).
* ``busbw``  -- algbw * f(n): f = 2(n-1)/n for all_reduce, (n-1)/n for
  all_gather, reduce_scatter and all_to_all. busbw is comparable to the
  hardware link bandwidth whatever the number of ranks.

Examples
--------
One node, four GPUs::

    torchrun --standalone --nproc_per_node=4 -m netai.bench.collective_bench \
        --op all_reduce --out data/raw/ar_4gpu.csv

Two nodes, one GPU each (run once per node, RANK = 0 / 1)::

    MASTER_ADDR=<node0-ip> MASTER_PORT=29561 WORLD_SIZE=2 RANK=<r> LOCAL_RANK=0 \
        python -m netai.bench.collective_bench --op all_reduce --out ar_2node.csv
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import json
import os
import platform
import socket
from pathlib import Path

import torch
import torch.distributed as dist

BUS_FACTOR = {
    "all_reduce": lambda n: 2.0 * (n - 1) / n,
    "all_gather": lambda n: (n - 1) / n,
    "reduce_scatter": lambda n: (n - 1) / n,
    "all_to_all": lambda n: (n - 1) / n,
}
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


def parse_size(text: str) -> int:
    text = text.strip().upper()
    mult = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30}
    if text[-1] in mult:
        return int(float(text[:-1]) * mult[text[-1]])
    return int(text)


def make_op(op: str, size: int, n: int, elem: int, dtype, dev):
    """Allocate buffers for one message size; return (callable, effective size)."""
    count = max(size // elem, 1)
    if op == "all_reduce":
        buf = torch.ones(count, dtype=dtype, device=dev)
        return (lambda: dist.all_reduce(buf)), count * elem, buf
    per = max(count // n, 1)
    if op == "all_gather":
        inp = torch.ones(per, dtype=dtype, device=dev)
        out = torch.empty(per * n, dtype=dtype, device=dev)
        return (lambda: dist.all_gather_into_tensor(out, inp)), per * n * elem, out
    if op == "reduce_scatter":
        inp = torch.ones(per * n, dtype=dtype, device=dev)
        out = torch.empty(per, dtype=dtype, device=dev)
        return (lambda: dist.reduce_scatter_tensor(out, inp)), per * n * elem, out
    if op == "all_to_all":
        inp = torch.ones(per * n, dtype=dtype, device=dev)
        out = torch.empty(per * n, dtype=dtype, device=dev)
        return (lambda: dist.all_to_all_single(out, inp)), per * n * elem, out
    raise ValueError(op)


def timed(fn, iters: int, dev) -> float:
    """Mean seconds per call measured with CUDA events, max over ranks."""
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize(dev)
    t = torch.tensor([start.elapsed_time(end) / 1e3 / iters], device=dev)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.item())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--op", default="all_reduce", choices=sorted(BUS_FACTOR))
    ap.add_argument("--min-bytes", default="8", help="smallest message, e.g. 8, 4K, 1M")
    ap.add_argument("--max-bytes", default="1G", help="largest message")
    ap.add_argument("--factor", type=int, default=2, help="size multiplier between steps")
    ap.add_argument("--dtype", default="float32", choices=sorted(DTYPES))
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--target-sec", type=float, default=0.25, help="timed seconds per size")
    ap.add_argument("--min-iters", type=int, default=5)
    ap.add_argument("--max-iters", type=int, default=500)
    ap.add_argument("--trials", type=int, default=5, help="timed trials per size; the median is reported")
    ap.add_argument("--label", default="", help="free-text tag stored in every row")
    ap.add_argument("--out", required=True, help="CSV path (rank 0 writes it, plus <out>.json metadata)")
    args = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    dev = torch.device("cuda", local_rank)
    dist.init_process_group("nccl", device_id=dev, timeout=_dt.timedelta(seconds=180))
    rank, n = dist.get_rank(), dist.get_world_size()
    dtype = DTYPES[args.dtype]
    elem = torch.tensor([], dtype=dtype).element_size()

    # correctness check on a small all_reduce of ones: every element must equal n
    chk = torch.ones(1024, dtype=torch.float32, device=dev)
    dist.all_reduce(chk)
    torch.cuda.synchronize(dev)
    assert torch.all(chk == n).item(), "all_reduce correctness check failed"

    sizes, s = [], parse_size(args.min_bytes)
    while s <= parse_size(args.max_bytes):
        sizes.append(s)
        s *= args.factor

    rows = []
    for size in sizes:
        fn, eff, _keep = make_op(args.op, size, n, elem, dtype, dev)
        for _ in range(args.warmup):
            fn()
        torch.cuda.synchronize(dev)
        est = timed(fn, 2, dev)
        iters = int(min(max(args.target_sec / max(est, 1e-7), args.min_iters), args.max_iters))
        # several independent trials; the median is robust to bursts from co-located jobs
        trials = sorted(timed(fn, iters, dev) for _ in range(args.trials))
        t = trials[len(trials) // 2]
        algbw = eff / t / 1e9
        busbw = algbw * BUS_FACTOR[args.op](n)
        rows.append({"label": args.label, "op": args.op, "nranks": n, "dtype": args.dtype,
                     "size_bytes": eff, "iters": iters, "trials": args.trials,
                     "time_us": t * 1e6, "time_min_us": trials[0] * 1e6, "time_max_us": trials[-1] * 1e6,
                     "algbw_GBps": algbw, "busbw_GBps": busbw,
                     "busbw_best_GBps": eff / trials[0] / 1e9 * BUS_FACTOR[args.op](n)})
        if rank == 0:
            print(f"{args.op:>14s} n={n} size={eff:>12d} B  t={t*1e6:11.2f} us  "
                  f"algbw={algbw:8.2f} GB/s  busbw={busbw:8.2f} GB/s  iters={iters}x{args.trials}", flush=True)
        del fn, _keep
        torch.cuda.empty_cache()

    # gather per-rank metadata to rank 0
    meta_local = {"rank": rank, "host": socket.gethostname(), "gpu": torch.cuda.get_device_name(dev),
                  "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "")}
    metas = [None] * n
    dist.all_gather_object(metas, meta_local)
    if rank == 0:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        meta = {
            "op": args.op, "world_size": n, "dtype": args.dtype, "label": args.label,
            "time_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "torch": torch.__version__, "nccl": ".".join(map(str, torch.cuda.nccl.version())),
            "cuda": torch.version.cuda, "python": platform.python_version(),
            "nccl_env": {k: v for k, v in os.environ.items() if k.startswith("NCCL_")},
            "ranks": metas,
        }
        out.with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
