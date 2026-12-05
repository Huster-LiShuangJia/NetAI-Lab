"""Reliable transport under random packet loss: go-back-N (GBN) vs selective repeat (SR).

The module links the textbook ARQ analysis to RDMA transports used in AI
clusters. It contains

* closed-form utilisation from the textbook (Stallings, *Data and Computer
  Communications*, ARQ performance analysis) and exact renewal formulas for
  the model simulated here;
* a fast event-driven simulator that skips loss-free runs with geometric
  draws (exact in distribution, cost proportional to the number of losses);
* a brute-force slot-by-slot reference simulator with explicit sender and
  receiver state machines, used by the tests to validate the fast simulator.

Model (shared by both simulators)
---------------------------------
* One sender, one receiver, one path. Time is slotted in units of the packet
  serialisation time ``T_f = (MTU + header) * 8 / C``. By default only the
  4096 B payload is counted (``header_bytes=0``), so the normalised goodput
  is the fraction of slots that carry new payload.
* Every data-packet transmission is lost independently with probability
  ``p``. Feedback packets (ACK / NAK / SACK) are never lost and have
  negligible size.
* Base RTT is the time from the start of a packet's transmission until its
  feedback reaches the sender (one serialisation plus two one-way delays),
  so ``rtt = RTT / T_f`` equals Stallings' ``1 + 2a``. The sender reacts at
  slot boundaries: feedback for the packet sent in slot ``u`` is acted on in
  slot ``u + R`` with ``R = ceil(rtt)``.
* Window and receive buffer are unlimited (``W >= 2a + 1`` as assumed by the
  textbook formulas); the sender transmits at line rate while it has data.
* One retransmission timer per connection. It expires ``RTO_s =
  ceil(RTO / T_f)`` slots after the latest timer event; timer events are the
  start of the message, every feedback arrival, every GBN go-back restart
  and every SR retransmission. The timer only matters when feedback stops
  (tail losses, or a lost retransmission under RoCE semantics).

Protocols
---------
``gbn`` (``mode="roce"``, default)
    Receiver behaviour of an InfiniBand/RoCE RC responder as implemented in
    Linux soft-RoCE (``drivers/infiniband/sw/rxe/rxe_resp.c``,
    ``check_psn``/``sent_psn_nak``): only the expected PSN is accepted; the
    first out-of-sequence arrival triggers one NAK (sequence error); further
    out-of-sequence packets are dropped silently until the expected PSN
    arrives. The sender goes back to the NAKed PSN and resends everything
    after it. If that retransmission is lost no second NAK is sent and
    recovery waits for the timer.
``gbn`` (``mode="textbook"``)
    As above, but the receiver NAKs again after every lost retransmission
    (it sees the PSN go backwards, i.e. a new round). This is the assumption
    behind the textbook formula.
``sr``
    Selective retransmission in the style of IRN / AWS SRD / UEC: the
    receiver buffers out-of-order data; each transmission carries a unique
    transmission sequence number, so the sender learns that a transmission
    was lost when feedback for any later transmission arrives (``R`` slots
    after that later transmission) and resends only the lost packet, ahead
    of new data. Losses with no later transmission are recovered by the
    timer.
"""
from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass

import numpy as np

__all__ = [
    "Link", "stallings_gbn", "stallings_sr", "renewal_gbn", "renewal_sr",
    "simulate_message", "simulate_steady", "reference_message",
    "message_completion", "steady_goodput", "threshold_crossing",
]

_BIG = 1 << 62  # "infinite" run length when p == 0


# --------------------------------------------------------------------------
# link parameters
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Link:
    """Physical parameters of the path.

    Parameters
    ----------
    rate_gbps : line rate C in Gb/s.
    rtt_us : base RTT in microseconds (start of transmission to feedback).
    rto_us : retransmission timeout in microseconds; must exceed the RTT.
    mtu_bytes : payload bytes per packet (default 4096, RoCE MTU).
    header_bytes : per-packet header bytes counted in the serialisation time
        (default 0: headers not counted).
    """

    rate_gbps: float
    rtt_us: float
    rto_us: float
    mtu_bytes: int = 4096
    header_bytes: int = 0

    def __post_init__(self):
        if self.rate_gbps <= 0 or self.mtu_bytes <= 0 or self.header_bytes < 0:
            raise ValueError("rate, MTU must be positive and header non-negative")
        if self.rtt_slots < 1.0:
            raise ValueError("RTT must be at least one packet time")
        if self.rto_us <= self.rtt_us:
            raise ValueError("RTO must be larger than the RTT (otherwise every "
                             "packet times out before its ACK can arrive)")

    @property
    def t_pkt(self) -> float:
        """Packet serialisation time T_f in seconds."""
        return (self.mtu_bytes + self.header_bytes) * 8.0 / (self.rate_gbps * 1e9)

    @property
    def rtt_slots(self) -> float:
        """RTT / T_f (= 1 + 2a in Stallings' notation)."""
        return self.rtt_us * 1e-6 / self.t_pkt

    @property
    def a(self) -> float:
        """Stallings' a = one-way propagation delay / frame time."""
        return (self.rtt_slots - 1.0) / 2.0

    @property
    def R(self) -> int:
        """Feedback delay in whole slots, ceil(RTT / T_f)."""
        return max(1, math.ceil(self.rtt_slots - 1e-9))

    @property
    def rto_slots(self) -> int:
        """Retransmission timeout in whole slots."""
        return math.ceil(self.rto_us * 1e-6 / self.t_pkt - 1e-9)

    def packets(self, message_bytes: int) -> int:
        """Number of MTU-sized packets for a message."""
        return max(1, math.ceil(message_bytes / self.mtu_bytes))

    def ideal_mct(self, message_bytes: int) -> float:
        """Loss-free completion time (s): last packet sent, then one RTT."""
        return (self.packets(message_bytes) - 1 + self.rtt_slots) * self.t_pkt


# --------------------------------------------------------------------------
# closed forms
# --------------------------------------------------------------------------
def stallings_gbn(p, a, window=math.inf):
    """Textbook go-back-N utilisation (Stallings).

    ``U = (1-p) / (1 + 2ap)`` if ``W >= 2a+1``, otherwise
    ``U = W(1-p) / ((2a+1)(1-p+Wp))``.
    """
    p = np.asarray(p, dtype=float)
    if window >= 2 * a + 1:
        return (1 - p) / (1 + 2 * a * p)
    return window * (1 - p) / ((2 * a + 1) * (1 - p + window * p))


def stallings_sr(p, a, window=math.inf):
    """Textbook selective-repeat utilisation: ``1-p`` if ``W >= 2a+1`` else ``W(1-p)/(2a+1)``."""
    p = np.asarray(p, dtype=float)
    if window >= 2 * a + 1:
        return 1 - p
    return window * (1 - p) / (2 * a + 1)


def renewal_gbn(p, R, rto_slots, mode="roce"):
    """Exact steady-state goodput of the simulated GBN model (renewal-reward).

    A renewal cycle is a loss-free run of ``G`` deliveries, the lost packet,
    its recovery and the successful retransmission. With
    ``E[G] = (1-p)/p`` and ``E[J] = p/(1-p)`` extra losses before the NAK
    trigger arrives:

    * textbook: every failed attempt costs ``1 + J + R`` slots, the number of
      failed attempts has mean ``1/(1-p)``:
      ``E[C] = 1/p + (1/(1-p) + R)/(1-p)``;
    * roce: the first failure costs ``1 + J + R``, every further failure one
      timeout: ``E[C] = 1/p + 1/(1-p) + R + p*RTO_s/(1-p)``.

    Goodput = ``(1/p) / E[C]``. The (negligible) chance that the timer fires
    before the NAK of the first loss is ignored.
    """
    p = np.asarray(p, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        if mode == "textbook":
            ec = 1 / p + (1 / (1 - p) + R) / (1 - p)
        elif mode == "roce":
            ec = 1 / p + 1 / (1 - p) + R + p * rto_slots / (1 - p)
        else:
            raise ValueError(f"unknown GBN mode {mode!r}")
        u = (1 / p) / ec
    return np.where(p > 0, u, 1.0)


def renewal_sr(p):
    """Steady-state SR goodput with unlimited window: exactly ``1 - p``."""
    return 1 - np.asarray(p, dtype=float)


# --------------------------------------------------------------------------
# random draws
# --------------------------------------------------------------------------
class _Draws:
    """Buffered uniforms in (0, 1] and geometric run lengths by inversion."""

    __slots__ = ("_rng", "_buf", "_i", "p", "_log_q", "_log_p")

    def __init__(self, rng: np.random.Generator, p: float, block: int = 1 << 14):
        if not 0.0 <= p < 1.0:
            raise ValueError("loss probability must satisfy 0 <= p < 1")
        self._rng = rng
        self._buf = []
        self._i = 0
        self.p = p
        self._log_q = math.log1p(-p) if p > 0 else 0.0
        self._log_p = math.log(p) if p > 0 else 0.0

    def u(self) -> float:
        if self._i >= len(self._buf):
            self._buf = (1.0 - self._rng.random(1 << 14)).tolist()
            self._i = 0
        v = self._buf[self._i]
        self._i += 1
        return v

    def lost(self) -> bool:
        """One Bernoulli(p) transmission outcome."""
        return self.u() <= self.p

    def successes(self) -> int:
        """Number of successful transmissions before the next loss."""
        if self.p <= 0:
            return _BIG
        return int(math.log(self.u()) / self._log_q)

    def losses(self) -> int:
        """Number of lost transmissions before the next success."""
        if self.p <= 0:
            return 0
        return int(math.log(self.u()) / self._log_p)


# --------------------------------------------------------------------------
# fast event-driven simulators
# --------------------------------------------------------------------------
def _gbn(M, d: _Draws, R: int, rto: int, mode: str, max_cycles=None):
    """Event-driven GBN. ``M`` packets (``math.inf`` = infinite backlog).

    Returns ``(delivered, slots, last_delivery_slot, timeouts)``.
    """
    t = 0            # first slot of the current in-order run
    e = 0            # next PSN expected by the receiver (= delivered in order)
    last_ev = 0      # latest timer event (slot)
    last_delivery = -1
    timeouts = 0
    cycles = 0
    while True:
        remaining = M - e
        g = d.successes()
        if g >= remaining:                       # rest of the message gets through
            last_delivery = t + remaining - 1
            t += remaining
            e = M
            break
        e += g
        s = t + g                                # slot in which PSN e is lost
        if s >= 1:                               # ACK of the previous in-order packet
            last_ev = max(last_ev, s - 1 + R)
        later = M - 1 - e                        # packets after the lost one
        nak_sent = False
        att = s
        while True:                              # recover PSN e
            nak_t = math.inf
            if mode == "textbook" or not nak_sent:
                j = d.losses()                   # later packets lost before one arrives
                if j < later:
                    nak_t = att + 1 + j + R
            tmo_t = last_ev + rto
            if nak_t <= tmo_t:
                r = nak_t
                nak_sent = True
            else:
                r = tmo_t
                timeouts += 1
            last_ev = r                          # go-back restart re-arms the timer
            if not d.lost():                     # retransmission in slot r arrives
                e += 1
                last_delivery = r
                t = r + 1
                break
            att = r
        cycles += 1
        if e >= M or (max_cycles is not None and cycles >= max_cycles):
            break
    return e, t, last_delivery, timeouts


def _sr(M, d: _Draws, R: int, rto: int, max_losses=None):
    """Event-driven SR. ``M`` packets (``math.inf`` = infinite backlog).

    Returns ``(delivered, slots, last_delivery_slot, timeouts)``.
    """
    t = 0
    new = 0                 # next new PSN
    delivered = 0
    last_delivery = -1
    last_ev = 0             # latest timer event
    heap = []               # (ready_slot, loss_slot, psn) detected losses
    pend = []               # (loss_slot, psn) losses not yet detected
    timeouts = 0
    n_loss = 0
    while delivered < M:
        if max_losses is not None and n_loss >= max_losses:
            break
        if heap and heap[0][0] <= t:             # retransmission has priority
            _, _, psn = heapq.heappop(heap)
            last_ev = max(last_ev, t)
            if d.lost():
                pend.append((t, psn))
                n_loss += 1
            else:
                delivered += 1
                last_delivery = t
                fb = t + R
                last_ev = max(last_ev, fb)
                for ls, q in pend:
                    heapq.heappush(heap, (fb, ls, q))
                pend.clear()
            t += 1
            continue
        if new < M:
            if pend:                              # need one more arrival to detect
                if d.lost():
                    pend.append((t, new))
                    n_loss += 1
                else:
                    delivered += 1
                    last_delivery = t
                    fb = t + R
                    last_ev = max(last_ev, fb)
                    for ls, q in pend:
                        heapq.heappush(heap, (fb, ls, q))
                    pend.clear()
                new += 1
                t += 1
                continue
            limit = M - new                       # new packets before a retx is due
            if heap:
                limit = min(limit, heap[0][0] - t)
            g = d.successes()
            if g >= limit:
                delivered += limit
                new += limit
                t += limit
                last_delivery = t - 1
                last_ev = max(last_ev, t - 1 + R)
            else:
                if g > 0:
                    delivered += g
                    last_delivery = t + g - 1
                    last_ev = max(last_ev, t + g - 1 + R)
                pend.append((t + g, new + g))
                n_loss += 1
                new += g + 1
                t += g + 1
            continue
        # idle: no new data and no retransmission due yet
        next_ready = heap[0][0] if heap else math.inf
        deadline = last_ev + rto if pend else math.inf
        if deadline < next_ready:                 # timer expiry
            t = deadline
            last_ev = deadline
            timeouts += 1
            for ls, q in pend:
                heapq.heappush(heap, (deadline, ls, q))
            pend.clear()
        else:
            t = next_ready
    return delivered, t, last_delivery, timeouts


def simulate_message(proto, n_packets, p, R, rto_slots, rng, mode="roce"):
    """Simulate one message of ``n_packets`` packets with the fast simulator.

    Returns ``(last_delivery_slot, timeouts)``; completion time in slots is
    ``last_delivery_slot + rtt_slots`` (the ACK of the last packet).
    """
    d = _Draws(rng, p)
    if proto == "gbn":
        _, _, last, tmo = _gbn(n_packets, d, R, rto_slots, mode)
    elif proto == "sr":
        _, _, last, tmo = _sr(n_packets, d, R, rto_slots)
    else:
        raise ValueError(f"unknown protocol {proto!r}")
    return last, tmo


def simulate_steady(proto, p, R, rto_slots, rng, mode="roce", n_events=20_000):
    """Long-run goodput (delivered packets per slot) with an infinite backlog.

    GBN stops after ``n_events`` renewal cycles (ratio estimator), SR after
    ``n_events`` lost transmissions. Returns ``(goodput, timeouts_per_loss)``.
    """
    if p <= 0:
        return 1.0, 0.0
    d = _Draws(rng, p)
    if proto == "gbn":
        e, t, _, tmo = _gbn(math.inf, d, R, rto_slots, mode, max_cycles=n_events)
    elif proto == "sr":
        e, t, _, tmo = _sr(math.inf, d, R, rto_slots, max_losses=n_events)
    else:
        raise ValueError(f"unknown protocol {proto!r}")
    return e / t, tmo / n_events


# --------------------------------------------------------------------------
# brute-force reference (slot by slot, explicit state machines)
# --------------------------------------------------------------------------
def reference_message(proto, n_packets, p, R, rto_slots, rng, mode="roce",
                      max_slots=10_000_000):
    """Slot-by-slot simulation of one message (slow; used for validation).

    Returns ``(last_delivery_slot, timeouts)`` like :func:`simulate_message`.
    """
    M = n_packets
    fb = deque()            # feedback in flight: (visible_slot, kind, value)
    last_ev = 0
    timeouts = 0
    t = 0
    if proto == "gbn":
        snd_nxt = snd_una = snd_max = 0
        expected, nak_sent, last_oos = 0, False, -1
        while t < max_slots:
            while fb and fb[0][0] <= t:
                vis, kind, val = fb.popleft()
                last_ev = max(last_ev, vis)
                snd_una = max(snd_una, val)
                if kind == "nak":
                    snd_nxt = val                 # go back
            if snd_una < snd_max and t >= last_ev + rto_slots:
                snd_nxt = snd_una                 # timeout: go back
                last_ev = t
                timeouts += 1
            if snd_nxt < M:
                psn = snd_nxt
                snd_nxt += 1
                snd_max = max(snd_max, snd_nxt)
                if rng.random() >= p:             # arrives at the receiver
                    if psn == expected:
                        expected += 1
                        nak_sent, last_oos = False, -1
                        fb.append((t + R, "ack", expected))
                        if expected == M:
                            return t, timeouts
                    elif psn > expected:
                        new_round = mode == "textbook" and psn <= last_oos
                        if not nak_sent or new_round:
                            fb.append((t + R, "nak", expected))
                            nak_sent = True
                        last_oos = psn
                    else:                         # duplicate: re-ACK
                        fb.append((t + R, "ack", expected))
            t += 1
        raise RuntimeError("reference GBN did not finish")
    if proto == "sr":
        outstanding = {}     # tsn -> psn, insertion (= tsn) order
        queue = deque()      # psn awaiting retransmission
        received = bytearray(M)
        n_recv = 0
        new = 0
        tsn = 0
        while t < max_slots:
            while fb and fb[0][0] <= t:
                vis, _, ftsn = fb.popleft()
                last_ev = max(last_ev, vis)
                for k in [k for k in outstanding if k < ftsn]:
                    queue.append(outstanding.pop(k))   # earlier transmission lost
                outstanding.pop(ftsn, None)
            if outstanding and t >= last_ev + rto_slots:
                for k in list(outstanding):
                    queue.append(outstanding.pop(k))
                last_ev = t
                timeouts += 1
            if queue:
                psn = queue.popleft()
                last_ev = max(last_ev, t)
            elif new < M:
                psn = new
                new += 1
            else:
                t += 1
                continue
            outstanding[tsn] = psn
            if rng.random() >= p:
                if not received[psn]:
                    received[psn] = 1
                    n_recv += 1
                fb.append((t + R, "sack", tsn))
                if n_recv == M:
                    return t, timeouts
            tsn += 1
            t += 1
        raise RuntimeError("reference SR did not finish")
    raise ValueError(f"unknown protocol {proto!r}")


# --------------------------------------------------------------------------
# convenience wrappers in physical units
# --------------------------------------------------------------------------
def message_completion(proto, link: Link, message_bytes, p, trials, seed=0, mode="roce"):
    """Monte Carlo message completion times (seconds) and timeout counts.

    Returns ``(mct, timeouts)`` as numpy arrays of length ``trials``.
    """
    rng = np.random.default_rng(seed)
    n = link.packets(message_bytes)
    d = _Draws(rng, p)
    mct = np.empty(trials)
    tmo = np.empty(trials, dtype=np.int64)
    for i in range(trials):
        if proto == "gbn":
            _, _, last, k = _gbn(n, d, link.R, link.rto_slots, mode)
        else:
            _, _, last, k = _sr(n, d, link.R, link.rto_slots)
        mct[i] = (last + link.rtt_slots) * link.t_pkt
        tmo[i] = k
    return mct, tmo


def steady_goodput(proto, link: Link, p, seed=0, mode="roce", n_events=20_000, n_batches=8):
    """Normalised steady-state goodput with a batch-means standard error.

    Normalised goodput = delivered payload / (C * time); it equals the
    fraction of slots carrying new packets times MTU/(MTU+header).
    """
    if p <= 0:
        return link.mtu_bytes / (link.mtu_bytes + link.header_bytes), 0.0, 0.0
    ss = np.random.SeedSequence(seed)
    vals, tmos = [], []
    per = max(1, n_events // n_batches)
    for child in ss.spawn(n_batches):
        g, tm = simulate_steady(proto, p, link.R, link.rto_slots,
                                np.random.default_rng(child), mode, per)
        vals.append(g)
        tmos.append(tm)
    scale = link.mtu_bytes / (link.mtu_bytes + link.header_bytes)
    vals = np.asarray(vals) * scale
    se = float(vals.std(ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0
    return float(vals.mean()), se, float(np.mean(tmos))


def threshold_crossing(ps, values, level=0.5):
    """Loss rate where ``values`` first drops below ``level`` (log-linear interp.).

    Returns ``nan`` if the curve never crosses.
    """
    ps = np.asarray(ps, dtype=float)
    v = np.asarray(values, dtype=float)
    below = np.nonzero(v < level)[0]
    if len(below) == 0 or below[0] == 0:
        return float("nan")
    i = below[0]
    x0, x1 = math.log10(ps[i - 1]), math.log10(ps[i])
    y0, y1 = v[i - 1], v[i]
    return float(10 ** (x0 + (level - y0) * (x1 - x0) / (y1 - y0)))
