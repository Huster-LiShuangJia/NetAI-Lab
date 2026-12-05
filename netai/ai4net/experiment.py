"""E4 protocol: in-distribution hold-out vs official test, known vs novel attacks.

For one seed:

1. Split KDDTrain+ 80/20, stratified by attack type -> ``fit`` / ``holdout``.
2. Supervised models (LR, RF, HGB, MLP) are trained on ``fit`` with binary
   labels (attack vs normal) and threshold 0.5.
3. Unsupervised detectors see only the normal records of ``fit``: 80 % to fit,
   20 % to set the alarm threshold at ``target_fpr`` (default 5 %).
4. Every model is scored on ``holdout`` (same distribution) and on KDDTest+
   (official test). On KDDTest+, attack rows are split into *known* types
   (present in KDDTrain+) and *novel* types (absent).
5. As a fairness check, supervised models are also evaluated on KDDTest+ at a
   matched operating point: threshold = (1 - target_fpr) quantile of their
   scores on the normal rows of ``holdout`` (operating point ``fpr``).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import metrics as M
from .models import (SUPERVISED, UNSUPERVISED, SupervisedModel, UnsupervisedModel,
                     calibrate_threshold)
from .nslkdd import CATEGORIES, FEATURES


def evaluate(scores, threshold, df: pd.DataFrame, novel: set[str]) -> dict:
    """Metrics for one model on one evaluation frame."""
    pred = (np.asarray(scores) > threshold).astype(int)
    y = df["is_attack"].to_numpy()
    out = M.binary_metrics(y, pred, scores)
    out["threshold"] = float(threshold)
    is_novel = df["attack"].isin(novel).to_numpy()
    out["recall_known"] = M.recall_on((y == 1) & ~is_novel, pred)
    out["recall_novel"] = M.recall_on((y == 1) & is_novel, pred)
    cat = df["category"].to_numpy()
    for c in CATEGORIES:
        out[f"recall_{c}"] = M.recall_on(cat == c, pred)
        out[f"recall_{c}_known"] = M.recall_on((cat == c) & ~is_novel, pred)
        out[f"recall_{c}_novel"] = M.recall_on((cat == c) & is_novel, pred)
    out["recall_by_type"] = M.group_recall(df["attack"].to_numpy(), y, pred)
    return out


def run_seed(train: pd.DataFrame, test: pd.DataFrame, seed: int,
             models=None, target_fpr: float = 0.05, holdout_frac: float = 0.2,
             n_jobs: int = 16, verbose: bool = True) -> list[dict]:
    models = list(models or (SUPERVISED + UNSUPERVISED))
    seen = set(train.loc[train.is_attack == 1, "attack"])
    novel = set(test.loc[test.is_attack == 1, "attack"]) - seen

    fit_df, hold_df = train_test_split(train, test_size=holdout_frac,
                                       stratify=train["attack"], random_state=seed)
    norm = fit_df[fit_df.is_attack == 0]
    norm_fit, norm_cal = train_test_split(norm, test_size=0.2, random_state=seed)

    evals = {"in_dist": hold_df, "test": test}
    records = []
    for name in models:
        t0 = time.time()
        if name in SUPERVISED:
            m = SupervisedModel(name, seed, n_jobs=n_jobs)
            m.fit(fit_df[FEATURES], fit_df["is_attack"])
        elif name in UNSUPERVISED:
            m = UnsupervisedModel(name, seed, target_fpr=target_fpr, n_jobs=n_jobs)
            m.fit(norm_fit[FEATURES], norm_cal[FEATURES])
        else:
            raise KeyError(name)
        fit_s = time.time() - t0
        scores = {k: m.score(df[FEATURES]) for k, df in evals.items()}
        for split, df in evals.items():
            r = evaluate(scores[split], m.threshold, df, novel)
            records.append({"seed": seed, "model": name, "kind": m.kind,
                            "split": split, "operating": "default",
                            "fit_seconds": fit_s, **r})
        if m.kind == "supervised":
            hold_normal = scores["in_dist"][hold_df["is_attack"].to_numpy() == 0]
            thr = calibrate_threshold(hold_normal, target_fpr)
            r = evaluate(scores["test"], thr, test, novel)
            records.append({"seed": seed, "model": name, "kind": m.kind,
                            "split": "test", "operating": "fpr",
                            "fit_seconds": fit_s, **r})
        if verbose:
            d = {rec["split"]: rec for rec in records[-3:] if rec["model"] == name
                 and rec["operating"] == "default"}
            print(f"seed {seed} {name:12s} fit {fit_s:6.1f}s  "
                  f"F1 in-dist {d['in_dist']['f1']:.3f}  test {d['test']['f1']:.3f}  "
                  f"recall known {d['test']['recall_known']:.3f} "
                  f"novel {d['test']['recall_novel']:.3f}", flush=True)
    return records


SCALAR_KEYS = (["accuracy", "precision", "recall", "f1", "auroc", "fpr",
                "recall_known", "recall_novel"]
               + [f"recall_{c}" for c in CATEGORIES]
               + [f"recall_{c}_{k}" for c in CATEGORIES for k in ("known", "novel")])


def aggregate(records: list[dict]) -> pd.DataFrame:
    """Mean and std over seeds for every (model, split, operating) cell."""
    df = pd.DataFrame([{k: v for k, v in r.items() if k != "recall_by_type"}
                       for r in records])
    g = df.groupby(["model", "kind", "split", "operating"], sort=False)
    mean = g[SCALAR_KEYS].mean().add_suffix("_mean")
    std = g[SCALAR_KEYS].std(ddof=1).add_suffix("_std")
    n = g.size().rename("n_seeds")
    return pd.concat([mean, std, n], axis=1).reset_index()


def type_recall_table(records: list[dict], split: str = "test",
                      operating: str = "default") -> pd.DataFrame:
    """Per-attack-type recall, mean over seeds, rows = types, cols = models."""
    rows = []
    for r in records:
        if r["split"] == split and r["operating"] == operating:
            for t, v in r["recall_by_type"].items():
                rows.append({"model": r["model"], "attack": t, "recall": v})
    df = pd.DataFrame(rows)
    return df.pivot_table(index="attack", columns="model", values="recall", aggfunc="mean")
