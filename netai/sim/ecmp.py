"""ECMP hash collisions for synchronous collectives (balls into bins).

Model
-----
``N`` equally large flows leave a switch (or a host bond) over ``K``
equal-cost uplinks. Each NIC sends at most 1 (flow-size units per flow-time);
each uplink carries ``r`` (``r = 1``: uplink rate = NIC rate; ``r = 2``:
uplinks twice as fast as the NICs, as in MegaScale's ToRs). Every flow is
cut into ``m`` sub-flows of size ``1/m`` (``m = 1``: classic per-flow ECMP;
``m`` = QPs/flows per connection; ``m`` = packets per flow: per-packet
spraying) and every sub-flow is hashed independently and uniformly onto one
uplink. If the busiest uplink carries ``C`` sub-flows it needs ``C/(m r)``
flow-times to drain, and no flow finishes faster than one flow-time (NIC
limit). A synchronous collective waits for its slowest flow, so its
completion time is ``max(1, C/(m r))``; the best possible time (perfectly
even load) is ``max(1, N/(K r))``. The *effective bandwidth fraction* is

    eta = max(1, N/(K r)) / max(1, C/(m r)),

which for ``r = 1`` and ``K <= N`` is the textbook ``(N/K) / max_load``.
The model is a fluid, single-stage view with max-min sharing on each uplink
and no other bottleneck: cascaded-hash polarisation over several tiers,
congestion control and the reordering cost of sub-flows are not modelled.

Analytic distribution of the maximum load ``C`` of ``n`` balls in ``k`` bins
----------------------------------------------------------------------------
* exact (big integers): number of assignments with every bin ``<= c`` by
  dynamic programming over bins, ``ways_b(t) = sum_j binom(t, j) ways_{b-1}(t-j)``;
* fast (floats, any size): Poissonisation. With ``X_i ~ Poisson(n/k)`` i.i.d.,
  ``P(C <= c) = F(c)^k * P(sum of truncated X_i = n) / P(Poisson(n) = n)``
  where ``F`` is the Poisson CDF and the truncated variables live on
  ``0..c``; the conditional sum is a ``k``-fold convolution.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy import stats

__all__ = [
    "max_load_cdf_exact", "max_load_cdf", "max_load_pmf", "collision_prob",
    "expected_max_load", "efficiency", "expected_efficiency", "efficiency_quantile",
    "simulate_max_load", "monte_carlo",
]


# --------------------------------------------------------------------------
# analytic distribution of the maximum bin load
# --------------------------------------------------------------------------
def max_load_cdf_exact(n: int, k: int):
    """Exact ``P(C <= c)`` for ``c = 0..n`` (Python ints; use for n, k <= ~200)."""
    if n < 0 or k < 1:
        raise ValueError("need n >= 0 and k >= 1")
    binom = [[math.comb(t, j) for j in range(t + 1)] for t in range(n + 1)]
    total = k ** n
    out = []
    for c in range(n + 1):
        ways = [1] + [0] * n                       # zero bins: only t = 0
        for _ in range(k):
            new = [0] * (n + 1)
            for t in range(n + 1):
                s = 0
                for j in range(min(c, t) + 1):
                    w = ways[t - j]
                    if w:
                        s += binom[t][j] * w
                new[t] = s
            ways = new
        out.append(ways[n] / total)
        if ways[n] == total:
            out.extend([1.0] * (n - c))
            break
    return np.asarray(out, dtype=float)


def _conv_power(q: np.ndarray, k: int, n: int) -> np.ndarray:
    """k-fold self-convolution of ``q`` truncated to length ``n+1``."""
    result = np.zeros(n + 1)
    result[0] = 1.0
    base = q[: n + 1].copy()
    while k:
        if k & 1:
            result = np.convolve(result, base)[: n + 1]
        k >>= 1
        if k:
            base = np.convolve(base, base)[: n + 1]
    return result


@lru_cache(maxsize=256)
def _cdf_cached(n: int, k: int) -> tuple:
    if n == 0:
        return (1.0,)
    lam = n / k
    log_pn = stats.poisson.logpmf(n, n)
    out = []
    lo = math.ceil(n / k)                          # C >= n/k always
    for c in range(n + 1):
        if c < lo:
            out.append(0.0)
            continue
        if c >= n:
            out.append(1.0)
            break
        j = np.arange(c + 1)
        pmf = stats.poisson.pmf(j, lam)
        F = pmf.sum()
        r = _conv_power(pmf / F, k, n)[n]
        val = 0.0 if r <= 0 else math.exp(k * math.log(F) + math.log(r) - log_pn)
        val = min(1.0, val)
        out.append(val)
        if val > 1 - 1e-15:
            out.extend([1.0] * (n - c))
            break
    return tuple(out[: n + 1])


def max_load_cdf(n: int, k: int) -> np.ndarray:
    """``P(C <= c)``, ``c = 0..n``, for ``n`` balls hashed into ``k`` bins (float method)."""
    if n < 0 or k < 1:
        raise ValueError("need n >= 0 and k >= 1")
    if k == 1:
        cdf = np.zeros(n + 1)
        cdf[n] = 1.0
        return cdf
    cdf = np.maximum.accumulate(np.asarray(_cdf_cached(int(n), int(k))))
    return cdf


def max_load_pmf(n: int, k: int) -> np.ndarray:
    """``P(C = c)`` for ``c = 0..n``."""
    cdf = max_load_cdf(n, k)
    return np.diff(np.concatenate([[0.0], cdf]))


def collision_prob(n: int, k: int) -> float:
    """P(at least one bin holds >= 2 balls) = 1 - k!/((k-n)! k^n) (birthday problem)."""
    if n > k:
        return 1.0
    log_none = sum(math.log1p(-i / k) for i in range(n))
    return max(0.0, float(-math.expm1(log_none)))


def expected_max_load(n: int, k: int) -> float:
    pmf = max_load_pmf(n, k)
    return float(np.dot(np.arange(len(pmf)), pmf))


# --------------------------------------------------------------------------
# effective bandwidth fraction
# --------------------------------------------------------------------------
def efficiency(max_count, n_flows: int, k_links: int, m_sub: int = 1, speed: float = 1.0):
    """eta = max(1, N/(K r)) / max(1, C/(m r)) for observed max sub-flow count(s) C."""
    if speed <= 0:
        raise ValueError("uplink speed ratio must be positive")
    c = np.asarray(max_count, dtype=float)
    return max(1.0, n_flows / (k_links * speed)) / np.maximum(1.0, c / (m_sub * speed))


def expected_efficiency(n_flows: int, k_links: int, m_sub: int = 1, speed: float = 1.0) -> float:
    """E[eta] from the analytic max-load distribution of ``N*m`` sub-flows."""
    n = n_flows * m_sub
    pmf = max_load_pmf(n, k_links)
    eta = efficiency(np.arange(n + 1), n_flows, k_links, m_sub, speed)
    return float(np.dot(pmf, eta))


def efficiency_quantile(n_flows: int, k_links: int, m_sub: int, q: float, speed: float = 1.0) -> float:
    """Lower q-quantile of eta (q = 0.01: the worst 1 % of collectives)."""
    n = n_flows * m_sub
    cdf = max_load_cdf(n, k_links)
    # eta decreases with C, so the q-quantile of eta is eta at the
    # (1-q)-quantile of C: the smallest c with P(C <= c) >= 1-q.
    c = int(np.searchsorted(cdf, 1 - q - 1e-12))
    return float(efficiency(min(c, n), n_flows, k_links, m_sub, speed))


# --------------------------------------------------------------------------
# Monte Carlo
# --------------------------------------------------------------------------
def simulate_max_load(n_flows: int, k_links: int, m_sub: int, trials: int, rng,
                      chunk: int = 20_000) -> np.ndarray:
    """Monte Carlo maximum sub-flow count per uplink (multinomial hashing)."""
    if n_flows < 1 or k_links < 1 or m_sub < 1 or trials < 1:
        raise ValueError("all sizes must be positive")
    n = n_flows * m_sub
    pv = np.full(k_links, 1.0 / k_links)
    out = np.empty(trials, dtype=np.int64)
    for s in range(0, trials, chunk):
        e = min(trials, s + chunk)
        out[s:e] = rng.multinomial(n, pv, size=e - s).max(axis=1)
    return out


def monte_carlo(n_flows: int, k_links: int, m_sub: int, trials: int, seed=0,
                speed: float = 1.0) -> dict:
    """Summary statistics of eta and of the max load from Monte Carlo."""
    rng = np.random.default_rng(seed)
    c = simulate_max_load(n_flows, k_links, m_sub, trials, rng)
    eta = efficiency(c, n_flows, k_links, m_sub, speed)
    return dict(mean_eta=float(eta.mean()), se_eta=float(eta.std(ddof=1) / math.sqrt(trials)),
                p01_eta=float(np.percentile(eta, 1)), p50_eta=float(np.median(eta)),
                mean_max_load=float((c / m_sub).mean()),
                p_any_shared=float(np.mean(c >= 2)) if m_sub == 1 else float("nan"))
