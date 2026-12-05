"""Tests for netai.sim.transport (E2: GBN vs SR under random loss)."""
import math

import numpy as np
import pytest

from netai.sim import transport as T


# ---- closed forms ---------------------------------------------------------
def test_stallings_formulas_limits():
    a = 7.0
    assert T.stallings_gbn(0.0, a) == pytest.approx(1.0)
    assert T.stallings_sr(0.0, a) == pytest.approx(1.0)
    # p = 0.1, a = 7: (0.9) / (1 + 1.4) = 0.375
    assert T.stallings_gbn(0.1, a) == pytest.approx(0.9 / 2.4)
    assert T.stallings_sr(0.1, a) == pytest.approx(0.9)
    # small window: W < 2a+1 caps utilisation at W/(2a+1)
    assert T.stallings_sr(0.0, a, window=5) == pytest.approx(5 / 15)
    assert T.stallings_gbn(0.0, a, window=5) == pytest.approx(5 / 15)


def test_renewal_textbook_close_to_stallings():
    # The renewal formula differs from Stallings only by integer RTT rounding
    # and by also charging the retransmission's own slot; check closeness.
    p = np.logspace(-6, -1, 30)
    for R in (16, 62, 245):
        a = (R - 1) / 2
        ren = T.renewal_gbn(p, R, 10 * R, "textbook")
        sta = T.stallings_gbn(p, a)
        assert np.max(np.abs(ren - sta)) < 0.04


def test_renewal_roce_below_textbook():
    p = np.logspace(-6, -1, 30)
    assert np.all(T.renewal_gbn(p, 62, 1600, "roce") <= T.renewal_gbn(p, 62, 1600, "textbook") + 1e-12)
    assert T.renewal_gbn(0.0, 62, 1600) == 1.0


def test_link_units():
    link = T.Link(400, 5, 100)
    # 4096 B at 400 Gb/s = 81.92 ns ; RTT 5 us = 61.04 packet times
    assert link.t_pkt == pytest.approx(81.92e-9)
    assert link.rtt_slots == pytest.approx(5e-6 / 81.92e-9)
    assert link.R == 62
    assert link.packets(4 << 20) == 1024
    assert link.ideal_mct(4 << 20) == pytest.approx((1023 + link.rtt_slots) * link.t_pkt)
    with_hdr = T.Link(400, 5, 100, header_bytes=58)
    assert with_hdr.t_pkt > link.t_pkt


def test_link_rejects_bad_rto():
    with pytest.raises(ValueError):
        T.Link(100, 20, 10)


def test_threshold_crossing():
    ps = [1e-4, 1e-3, 1e-2, 1e-1]
    vals = [0.99, 0.9, 0.6, 0.4]
    x = T.threshold_crossing(ps, vals, 0.5)
    assert 1e-2 < x < 1e-1
    assert math.isnan(T.threshold_crossing(ps, [1, 1, 1, 1], 0.5))


# ---- fast simulator vs exact formulas ------------------------------------
@pytest.mark.parametrize("p", [1e-3, 1e-2, 5e-2])
@pytest.mark.parametrize("mode", ["textbook", "roce"])
def test_gbn_steady_matches_renewal(p, mode):
    R, rto = 30, 300
    g, _ = T.simulate_steady("gbn", p, R, rto, np.random.default_rng(1), mode, n_events=60_000)
    assert g == pytest.approx(float(T.renewal_gbn(p, R, rto, mode)), rel=0.02)


@pytest.mark.parametrize("p", [1e-3, 1e-2, 1e-1])
def test_sr_steady_is_one_minus_p(p):
    g, _ = T.simulate_steady("sr", p, 62, 1300, np.random.default_rng(2), n_events=60_000)
    assert g == pytest.approx(1 - p, abs=3e-3)


def test_zero_loss_is_ideal():
    for proto in ("gbn", "sr"):
        last, tmo = T.simulate_message(proto, 500, 0.0, 10, 40, np.random.default_rng(0))
        assert last == 499 and tmo == 0
        last, tmo = T.reference_message(proto, 500, 0.0, 10, 40, np.random.default_rng(0))
        assert last == 499 and tmo == 0
    assert T.simulate_steady("gbn", 0.0, 10, 40, np.random.default_rng(0))[0] == 1.0


def test_single_packet_lost_needs_timeout():
    # A one-packet message has no later packet to reveal the loss: only the
    # timer can recover it, for both protocols.
    rng = np.random.default_rng(3)
    for proto in ("gbn", "sr"):
        res = [T.simulate_message(proto, 1, 0.5, 10, 40, rng) for _ in range(2000)]
        lasts = np.array([r[0] for r in res])
        tmos = np.array([r[1] for r in res])
        assert np.all(lasts[tmos == 0] == 0)
        assert np.all(lasts[tmos > 0] >= 40)
        # P(no timeout) = 1 - p
        assert np.mean(tmos == 0) == pytest.approx(0.5, abs=0.04)


# ---- fast simulator vs brute-force reference -----------------------------
@pytest.mark.parametrize("proto,mode", [("gbn", "roce"), ("gbn", "textbook"), ("sr", "roce")])
@pytest.mark.parametrize("p", [0.01, 0.08])
def test_fast_matches_reference_distribution(proto, mode, p):
    n, R, rto, trials = 150, 8, 30, 3000
    rng_f = np.random.default_rng(10)
    rng_r = np.random.default_rng(20)
    fast = np.array([T.simulate_message(proto, n, p, R, rto, rng_f, mode)[0] for _ in range(trials)])
    ref = np.array([T.reference_message(proto, n, p, R, rto, rng_r, mode)[0] for _ in range(trials)])
    se = math.sqrt(fast.var() / trials + ref.var() / trials)
    assert abs(fast.mean() - ref.mean()) < 4 * se + 0.5
    # quantiles agree too
    for q in (50, 90):
        assert np.percentile(fast, q) == pytest.approx(np.percentile(ref, q), rel=0.06, abs=2)


def test_ordering_sr_beats_gbn():
    link = T.Link(400, 5, 100)
    gb, _, _ = T.steady_goodput("gbn", link, 1e-2, seed=0, n_events=20_000)
    sr, _, _ = T.steady_goodput("sr", link, 1e-2, seed=0, n_events=20_000)
    assert sr > gb
    # longer RTT hurts GBN more
    link20 = T.Link(400, 20, 100)
    gb20, _, _ = T.steady_goodput("gbn", link20, 1e-2, seed=0, n_events=20_000)
    assert gb20 < gb


def test_message_completion_deterministic_seed():
    link = T.Link(100, 5, 100)
    a, _ = T.message_completion("gbn", link, 1 << 20, 1e-2, 50, seed=7)
    b, _ = T.message_completion("gbn", link, 1 << 20, 1e-2, 50, seed=7)
    assert np.array_equal(a, b)
    assert np.all(a >= link.ideal_mct(1 << 20) - 1e-15)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        T.simulate_message("tcp", 10, 0.1, 5, 20, np.random.default_rng(0))
    with pytest.raises(ValueError):
        T.simulate_message("gbn", 10, 1.0, 5, 20, np.random.default_rng(0))
