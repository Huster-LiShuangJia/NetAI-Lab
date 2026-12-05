"""Metric sanity checks."""
import math

import numpy as np

from netai.ai4net import metrics as M
from netai.ai4net.models import calibrate_threshold


def test_binary_metrics_hand_example():
    y = [1, 1, 1, 0, 0, 0, 0, 1]
    p = [1, 1, 0, 0, 1, 0, 0, 1]
    s = [0.9, 0.8, 0.4, 0.1, 0.6, 0.2, 0.3, 0.7]
    m = M.binary_metrics(y, p, s)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (3, 1, 1, 3)
    assert math.isclose(m["accuracy"], 6 / 8)
    assert math.isclose(m["precision"], 3 / 4)
    assert math.isclose(m["recall"], 3 / 4)
    assert math.isclose(m["f1"], 3 / 4)
    assert math.isclose(m["fpr"], 1 / 4)
    # positives 0.9,0.8,0.4,0.7 vs negatives 0.1,0.6,0.2,0.3: 15 of 16 pairs ordered
    assert math.isclose(m["auroc"], 15 / 16)


def test_perfect_and_degenerate():
    m = M.binary_metrics([0, 1], [0, 1], [0.0, 1.0])
    assert m["f1"] == 1.0 and m["auroc"] == 1.0 and m["fpr"] == 0.0
    m = M.binary_metrics([1, 1], [1, 0], [0.3, 0.2])
    assert math.isnan(m["auroc"])        # single class: AUROC undefined


def test_recall_helpers():
    pred = np.array([1, 0, 1, 1, 0])
    assert M.recall_on([True, True, False, False, False], pred) == 0.5
    assert math.isnan(M.recall_on([False] * 5, pred))
    g = M.group_recall(["a", "a", "b", "n", "b"], [1, 1, 1, 0, 1], pred)
    assert g == {"a": 0.5, "b": 0.5}


def test_threshold_hits_target_fpr():
    rng = np.random.default_rng(1)
    normal = rng.normal(size=20000)
    thr = calibrate_threshold(normal, 0.05)
    fpr = float((normal > thr).mean())
    assert 0.045 <= fpr <= 0.05
    fresh = rng.normal(size=20000)
    assert abs(float((fresh > thr).mean()) - 0.05) < 0.01
