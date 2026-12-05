"""Step-time what-if for data-parallel (DP) and tensor-parallel (TP) training.

Compute follows the usual transformer FLOP counts (Kaplan et al.; Narayanan et
al., SC'21): about 6 FLOPs per parameter per token for forward + backward,
of which the backward pass is two thirds. One transformer layer costs
``72 b s h^2 (1 + s / 6h)`` FLOPs for forward + backward without activation
recomputation.

Communication uses the alpha-beta model of :mod:`netai.model.alpha_beta`:

* DP: one AllReduce of all gradients per optimizer step, split into buckets
  (each bucket pays one ``alpha``). Two bounds are reported: no overlap
  (``t_comp + t_comm``) and ideal overlap with the backward pass
  (``t_fwd + max(t_bwd, t_comm)``). Real systems sit between the two.
* TP (Megatron-style): 4 AllReduces of ``b*s*h`` activations per layer and
  micro-batch (2 forward, 2 backward), on the critical path, no overlap.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .alpha_beta import Link, allreduce_time

MiB = 1 << 20


@dataclass(frozen=True)
class Accelerator:
    """Dense BF16 peak and the model FLOPs utilisation (MFU) achieved on it."""

    name: str
    peak_flops: float
    mfu: float = 0.40

    @property
    def eff_flops(self) -> float:
        return self.peak_flops * self.mfu


#: Vendor dense BF16 peaks (evidence/hw_trend.csv); MFU 40 % follows the
#: 38-43 % that Llama 3 405B reached on 16K H100 GPUs.
H100 = Accelerator("H100", 989e12, 0.40)
B200 = Accelerator("B200", 2250e12, 0.40)


def dp_step(params: float, tokens_per_gpu: float, n_gpus: int, acc: Accelerator, link: Link,
            grad_bytes: int = 2, bucket_bytes: int = 25 * MiB) -> dict[str, float]:
    """Pure data parallelism (every GPU holds a full replica)."""
    if params <= 0 or tokens_per_gpu <= 0 or n_gpus < 1:
        raise ValueError("params, tokens_per_gpu must be > 0 and n_gpus >= 1")
    t_comp = 6.0 * params * tokens_per_gpu / acc.eff_flops
    t_fwd, t_bwd = t_comp / 3.0, 2.0 * t_comp / 3.0
    size = params * grad_bytes
    if n_gpus == 1:
        t_comm = 0.0
    else:
        n_buckets = math.ceil(size / bucket_bytes)
        t_comm = (n_buckets - 1) * link.alpha_s + allreduce_time(size, n_gpus, link)
    t_none = t_comp + t_comm
    t_ideal = t_fwd + max(t_bwd, t_comm)
    return {
        "t_comp_s": t_comp,
        "t_comm_s": t_comm,
        "comm_to_comp": t_comm / t_comp,
        "t_step_no_overlap_s": t_none,
        "t_step_ideal_overlap_s": t_ideal,
        "eff_no_overlap": t_comp / t_none,
        "eff_ideal_overlap": t_comp / t_ideal,
    }


def dp_hide_bandwidth(tokens_per_gpu: float, n_gpus: int, acc: Accelerator) -> float:
    """Bus bandwidth (bytes/s) at which the gradient AllReduce just fits under
    the backward pass (alpha neglected): 2(n-1)/n * 2*P / B = 4*P*T/F  ->
    B = (n-1)/n * F / T. Independent of the parameter count P."""
    return (n_gpus - 1) / n_gpus * acc.eff_flops / tokens_per_gpu


def tp_layer(h: int, s: int, b: int, t: int, acc: Accelerator, link: Link,
             act_bytes: int = 2) -> dict[str, float]:
    """Per layer and micro-batch, per GPU, with tensor-parallel degree ``t``."""
    if min(h, s, b, t) < 1:
        raise ValueError("h, s, b, t must be >= 1")
    flops = 72.0 * b * s * h * h * (1.0 + s / (6.0 * h)) / t
    t_comp = flops / acc.eff_flops
    size = b * s * h * act_bytes
    t_comm = 4.0 * allreduce_time(size, t, link) if t > 1 else 0.0
    return {
        "t_comp_s": t_comp,
        "t_comm_s": t_comm,
        "bytes_per_layer": 4.0 * size * (2.0 * (t - 1) / t),
        "comm_share": t_comm / (t_comm + t_comp),
    }
