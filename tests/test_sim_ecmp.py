"""Tests for netai.sim.ecmp (E3: ECMP hash collisions, balls into bins)."""
import math

import numpy as np
import pytest

from netai.sim import ecmp as E


def test_n4_k4_by_hand():
    # 4 flows on 4 links: max load 1/2/3/4 in 24/180/48/4 of 256 assignments
    pmf = E.max_load_pmf(4, 4)
    assert pmf[1:] == pytest.approx(np.array([24, 180, 48, 4]) / 256)
    assert E.expected_efficiency(4, 4) == pytest.approx(131 / 256)
    # uplinks twice the NIC rate: C <= 2 costs nothing
    assert E.expected_efficiency(4, 4, speed=2.0) == pytest.approx(238 / 256)
    assert E.collision_prob(4, 4) == pytest.approx(1 - 24 / 256)


@pytest.mark.parametrize("n,k", [(5, 3), (16, 16), (32, 8), (64, 16), (40, 64)])
def test_poissonisation_matches_exact(n, k):
    assert E.max_load_cdf(n, k) == pytest.approx(E.max_load_cdf_exact(n, k), abs=1e-10)


def test_pmf_is_distribution():
    for n, k in [(1, 1), (7, 1), (16, 32), (256, 16)]:
        pmf = E.max_load_pmf(n, k)
        assert pmf.min() >= -1e-12
        assert pmf.sum() == pytest.approx(1.0)
        assert E.expected_max_load(n, k) >= n / k - 1e-9


def test_efficiency_definition():
    # perfectly even: eta = 1
    assert E.efficiency(1, 8, 8) == 1.0
    assert E.efficiency(4, 16, 4) == 1.0
    # two flows on one link of an N = K fabric: half speed
    assert E.efficiency(2, 8, 8) == 0.5
    # m sub-flows: C counts sub-flows of size 1/m
    assert E.efficiency(6, 4, 4, m_sub=4) == pytest.approx(4 / 6)


def test_quantile_and_monotone_in_m():
    assert E.efficiency_quantile(16, 16, 1, 0.01) == pytest.approx(0.2)
    means = [E.expected_efficiency(16, 16, m) for m in (1, 4, 16, 64)]
    assert all(b > a for a, b in zip(means, means[1:]))


def test_monte_carlo_agrees_with_analytic():
    for n, k, m, sp in [(8, 8, 1, 1.0), (16, 16, 4, 1.0), (16, 16, 4, 2.0), (16, 2, 1, 1.0)]:
        mc = E.monte_carlo(n, k, m, 40_000, seed=1, speed=sp)
        an = E.expected_efficiency(n, k, m, sp)
        assert abs(mc["mean_eta"] - an) < 5 * mc["se_eta"] + 1e-9


def test_bad_inputs():
    with pytest.raises(ValueError):
        E.max_load_cdf(4, 0)
    with pytest.raises(ValueError):
        E.efficiency(1, 4, 4, speed=0)
    with pytest.raises(ValueError):
        E.simulate_max_load(0, 4, 1, 10, np.random.default_rng(0))
