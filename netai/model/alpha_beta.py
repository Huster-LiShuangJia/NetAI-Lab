"""Alpha-beta (Hockney) cost model for collectives, calibrated by the E1 measurements.

A collective on ``n`` ranks that moves ``S`` bytes per rank is modelled as::

    t = alpha + c(n) * S / busbw

where ``busbw`` is the bus bandwidth defined by nccl-tests and ``c(n)`` the
matching factor (``2(n-1)/n`` for AllReduce, ``(n-1)/n`` for ReduceScatter,
AllGather and AllToAll). ``alpha`` is the measured small-message time of one
collective (the median over messages <= 1 KiB in E1). NCCL switches to tree /
low-latency protocols for small messages, so this term grows only slowly with
``n``; we keep it fixed, which matters only for messages of a few hundred KiB
or less.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ALPHA_BETA_JSON = ROOT / "data" / "raw" / "alpha_beta.json"

GB = 1e9

#: E1 results (2026-12-04, two servers, NCCL 2.28.9), used when the JSON file is missing.
#: key: (alpha in us, bus bandwidth at 1 GiB in GB/s)
E1_DEFAULTS = {
    "inter_rdma_all_reduce": (22.09, 47.91),   # 400 Gb/s RoCEv2, GPUDirect RDMA
    "inter_tcp_all_reduce": (42.27, 2.90),     # TCP over one 25 Gb/s member of a 2x25G bond
    "intra_pix_all_reduce": (9.75, 44.18),     # two GPUs under one PCIe 5.0 switch
    "intra_rc_all_reduce": (10.07, 43.79),     # two GPUs across the CPU root complex
    "inter_rdma_all_to_all": (21.03, 24.38),
}

#: Vendor specifications (per GPU, one direction), see evidence/hw_trend.csv.
NVLINK_H100_GBPS = 450.0   # 900 GB/s bidirectional (NVIDIA H100 product page)
NVLINK_H800_GBPS = 200.0   # 400 GB/s bidirectional (DeepSeek ISCA'25, Zhao et al.)
NVLINK_B200_GBPS = 900.0   # 1.8 TB/s bidirectional (NVIDIA HGX page)


@dataclass(frozen=True)
class Link:
    """A communication path: per-collective latency and bus bandwidth."""

    name: str
    alpha_s: float
    busbw_Bps: float
    source: str = ""

    @property
    def busbw_Gbps(self) -> float:
        return self.busbw_Bps * 8 / GB


def collective_factor(op: str, n: int) -> float:
    """nccl-tests bus-bandwidth factor c(n)."""
    if n <= 1:
        return 0.0
    if op == "all_reduce":
        return 2.0 * (n - 1) / n
    if op in ("reduce_scatter", "all_gather", "all_to_all"):
        return (n - 1) / n
    if op in ("broadcast", "reduce"):
        return 1.0
    raise ValueError(f"unknown collective {op!r}")


def collective_time(size_bytes: float, n: int, link: Link, op: str = "all_reduce") -> float:
    """Seconds for one collective of ``size_bytes`` per rank on ``n`` ranks."""
    if size_bytes < 0:
        raise ValueError("size_bytes must be >= 0")
    if n <= 1:
        return 0.0
    return link.alpha_s + collective_factor(op, n) * size_bytes / link.busbw_Bps


def allreduce_time(size_bytes: float, n: int, link: Link) -> float:
    return collective_time(size_bytes, n, link, "all_reduce")


def load_measured(path: Path | str | None = None) -> dict[str, Link]:
    """Links measured in E1 (falls back to the recorded E1 values)."""
    p = Path(path) if path else ALPHA_BETA_JSON
    links: dict[str, Link] = {}
    data = json.loads(p.read_text()) if p.exists() else {}
    for key, (a_us, bw) in E1_DEFAULTS.items():
        rec = data.get(key)
        if rec:
            a_us, bw = rec["alpha_us"], rec["busbw_1GiB_GBps"]
            src = f"E1 measured ({p.name})"
        else:
            src = "E1 recorded defaults"
        links[key] = Link(key, a_us * 1e-6, bw * GB, src)
    return links


def spec_link(name: str, busbw_GBps: float, alpha_s: float) -> Link:
    """A link known only from a vendor specification (bandwidth is an upper bound)."""
    return Link(name, alpha_s, busbw_GBps * GB, "vendor specification")
