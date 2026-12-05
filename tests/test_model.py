"""Tests for the alpha-beta cost model and the DP/TP step-time what-if (E5)."""
import math

import pytest

from netai.model import alpha_beta as AB
from netai.model import training as TR


def link(alpha_us=0.0, gbytes=50.0):
    return AB.Link("t", alpha_us * 1e-6, gbytes * 1e9)


def test_collective_factors():
    assert AB.collective_factor("all_reduce", 1) == 0.0
    assert AB.collective_factor("all_reduce", 2) == 1.0
    assert AB.collective_factor("all_reduce", 4) == 1.5
    assert AB.collective_factor("all_gather", 4) == 0.75
    assert AB.collective_factor("broadcast", 8) == 1.0
    with pytest.raises(ValueError):
        AB.collective_factor("gossip", 4)


def test_allreduce_time_hand_calc():
    # 1 GB on 2 ranks: alpha + 2(n-1)/n * S / B = 10 us + 1e9 / 50e9
    t = AB.allreduce_time(1e9, 2, link(10, 50))
    assert t == pytest.approx(10e-6 + 0.02)
    assert AB.allreduce_time(1e9, 1, link(10, 50)) == 0.0
    with pytest.raises(ValueError):
        AB.allreduce_time(-1, 2, link())


def test_load_measured_has_e1_links():
    m = AB.load_measured()
    for k in ("inter_rdma_all_reduce", "inter_tcp_all_reduce", "intra_pix_all_reduce"):
        assert k in m
    assert m["inter_rdma_all_reduce"].alpha_s == pytest.approx(22.09e-6, rel=0.01)
    assert m["inter_rdma_all_reduce"].busbw_Bps == pytest.approx(47.91e9, rel=0.01)
    assert m["inter_tcp_all_reduce"].busbw_Gbps == pytest.approx(23.2, rel=0.01)


def test_load_measured_falls_back_to_defaults(tmp_path):
    m = AB.load_measured(tmp_path / "missing.json")
    assert m["inter_rdma_all_reduce"].source == "E1 recorded defaults"
    assert m["inter_rdma_all_reduce"].alpha_s == pytest.approx(22.09e-6)


def test_dp_step_hand_calc():
    acc = TR.Accelerator("x", 2.5e15, 0.4)          # 1e15 FLOP/s effective
    r = TR.dp_step(1e9, 1000, 2, acc, link(0, 1000))  # 2 GB of grads over 1 TB/s
    assert r["t_comp_s"] == pytest.approx(6e-3)
    assert r["t_comm_s"] == pytest.approx(2e-3)
    assert r["eff_no_overlap"] == pytest.approx(0.75)
    assert r["eff_ideal_overlap"] == pytest.approx(1.0)


def test_dp_bucket_alpha_count():
    acc = TR.Accelerator("x", 2.5e15, 0.4)
    size = 1e9 * 2
    n_buckets = math.ceil(size / (25 * TR.MiB))
    r0 = TR.dp_step(1e9, 1000, 2, acc, link(0, 1000))
    r1 = TR.dp_step(1e9, 1000, 2, acc, link(10, 1000))
    assert r1["t_comm_s"] - r0["t_comm_s"] == pytest.approx(n_buckets * 10e-6)


def test_dp_ratio_independent_of_model_size():
    acc = TR.H100
    a = TR.dp_step(1e9, 16384, 16, acc, link(0, 50))
    b = TR.dp_step(7e10, 16384, 16, acc, link(0, 50))
    assert a["comm_to_comp"] == pytest.approx(b["comm_to_comp"])


def test_dp_hide_bandwidth_is_the_knee():
    acc = TR.Accelerator("x", 2.5e15, 0.4)
    b = TR.dp_hide_bandwidth(1000, 2, acc)          # (n-1)/n * F / T
    assert b == pytest.approx(5e11)
    at = TR.dp_step(1e9, 1000, 2, acc, AB.Link("k", 0.0, b))
    below = TR.dp_step(1e9, 1000, 2, acc, AB.Link("k", 0.0, b * 0.9))
    assert at["eff_ideal_overlap"] == pytest.approx(1.0)
    assert below["eff_ideal_overlap"] < 1.0


def test_tp_bytes_match_megatron_formula():
    # 8 b s h (t-1)/t elements per layer and micro-batch (Narayanan et al.), 2 bytes each
    r = TR.tp_layer(12288, 2048, 1, 8, TR.H100, link(0, 50))
    assert r["bytes_per_layer"] == pytest.approx(8 * 2048 * 12288 * 7 / 8 * 2)
    assert r["t_comm_s"] == pytest.approx(r["bytes_per_layer"] / 50e9)
    flops = 72 * 2048 * 12288 ** 2 * (1 + 2048 / (6 * 12288)) / 8
    assert r["t_comp_s"] == pytest.approx(flops / TR.H100.eff_flops)


def test_tp_share_falls_with_bandwidth_and_hidden_size():
    slow = TR.tp_layer(12288, 2048, 1, 8, TR.H100, link(10, 50))
    fast = TR.tp_layer(12288, 2048, 1, 8, TR.H100, link(10, 450))
    small_h = TR.tp_layer(4096, 2048, 1, 8, TR.H100, link(10, 450))
    assert fast["comm_share"] < slow["comm_share"]
    assert small_h["comm_share"] > fast["comm_share"]
    assert TR.tp_layer(4096, 2048, 1, 1, TR.H100, link())["comm_share"] == 0.0
    with pytest.raises(ValueError):
        TR.tp_layer(0, 2048, 1, 8, TR.H100, link())
