"""Detection metrics for E4 (attack = positive class)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def binary_metrics(y_true, y_pred, scores=None) -> dict:
    """Accuracy, precision, recall, F1, false-positive rate and AUROC."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(y_pred).astype(int)
    tp = int(((p == 1) & (y == 1)).sum())
    fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum())
    tn = int(((p == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    out = {
        "accuracy": (tp + tn) / len(y),
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "fpr": fp / (fp + tn) if fp + tn else float("nan"),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }
    if scores is not None and 0 < y.sum() < len(y):
        out["auroc"] = float(roc_auc_score(y, scores))
    else:
        out["auroc"] = float("nan")
    return out


def recall_on(mask, y_pred) -> float:
    """Fraction of rows selected by ``mask`` (all attacks) that are flagged."""
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return float("nan")
    return float(np.asarray(y_pred)[m].mean())


def group_recall(groups, is_attack, y_pred) -> dict:
    """Recall per group label over attack rows (e.g. per category or type)."""
    g = np.asarray(groups)
    a = np.asarray(is_attack).astype(bool)
    p = np.asarray(y_pred)
    return {str(k): float(p[a & (g == k)].mean()) for k in sorted(set(g[a]))}
