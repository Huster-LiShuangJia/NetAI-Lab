"""Detectors for E4: four supervised classifiers and two normal-only detectors.

All models share one preprocessing recipe: one-hot encoding of the three
categorical fields (unseen categories at test time map to all-zeros) and
``log1p`` + standardisation of the 38 numeric fields (byte counts and
durations are heavy-tailed; rates in [0, 1] are barely changed by log1p).

Supervised models output P(attack). Unsupervised detectors are fitted on
normal records only and output an anomaly score; their alarm threshold is the
(1 - target_fpr) quantile of scores on held-out *normal* records, i.e. the
false-positive rate is fixed on validation data and never tuned on attacks.
"""
from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import (HistGradientBoostingClassifier, IsolationForest,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .nslkdd import CATEGORICAL, NUMERIC

SUPERVISED = ["LR", "RF", "HGB", "MLP"]
UNSUPERVISED = ["IForest", "Mahalanobis"]
ALL_MODELS = SUPERVISED + UNSUPERVISED

#: display names used in tables and figures
DISPLAY = {
    "LR": "逻辑回归", "RF": "随机森林", "HGB": "梯度提升树", "MLP": "多层感知机",
    "IForest": "孤立森林", "Mahalanobis": "马氏距离",
}


def _log1p_nonneg(x):
    return np.log1p(np.clip(np.asarray(x, dtype=float), 0.0, None))


def make_preprocessor(categorical=CATEGORICAL, numeric=NUMERIC) -> ColumnTransformer:
    num = make_pipeline(FunctionTransformer(_log1p_nonneg, feature_names_out="one-to-one"),
                        StandardScaler())
    cat = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer([("cat", cat, list(categorical)), ("num", num, list(numeric))])


def make_classifier(name: str, seed: int, n_jobs: int = 16):
    if name == "LR":
        return LogisticRegression(max_iter=2000, C=1.0)
    if name == "RF":
        return RandomForestClassifier(n_estimators=200, n_jobs=n_jobs, random_state=seed)
    if name == "HGB":
        return HistGradientBoostingClassifier(random_state=seed)
    if name == "MLP":
        return MLPClassifier(hidden_layer_sizes=(128, 64), early_stopping=True,
                             max_iter=200, random_state=seed)
    raise KeyError(name)


class MahalanobisDetector:
    """Gaussian model of normal traffic; score = squared Mahalanobis distance.

    Ledoit-Wolf shrinkage keeps the covariance invertible despite constant
    and one-hot columns.
    """

    def fit(self, X, y=None):
        self.cov_ = LedoitWolf().fit(np.asarray(X, dtype=float))
        return self

    def score_samples(self, X):
        return self.cov_.mahalanobis(np.asarray(X, dtype=float))


class _IForestScore:
    def __init__(self, seed: int, n_jobs: int):
        self.m = IsolationForest(n_estimators=200, random_state=seed, n_jobs=n_jobs)

    def fit(self, X, y=None):
        self.m.fit(X)
        return self

    def score_samples(self, X):
        # sklearn's score is high for normal points; negate so high = anomalous
        return -self.m.score_samples(X)


def make_detector(name: str, seed: int, n_jobs: int = 16):
    if name == "IForest":
        return _IForestScore(seed, n_jobs)
    if name == "Mahalanobis":
        return MahalanobisDetector()
    raise KeyError(name)


class SupervisedModel:
    """Preprocess + classifier; ``score`` returns P(attack)."""

    kind = "supervised"

    def __init__(self, name: str, seed: int, n_jobs: int = 16, **pre_kw):
        self.name = name
        self.pipe = Pipeline([("pre", make_preprocessor(**pre_kw)),
                              ("clf", make_classifier(name, seed, n_jobs))])
        self.threshold = 0.5

    def fit(self, X, y):
        self.pipe.fit(X, y)
        return self

    def score(self, X):
        return self.pipe.predict_proba(X)[:, 1]


class UnsupervisedModel:
    """Preprocess + normal-only detector with an FPR-calibrated threshold."""

    kind = "unsupervised"

    def __init__(self, name: str, seed: int, target_fpr: float = 0.05, n_jobs: int = 16,
                 **pre_kw):
        self.name = name
        self.target_fpr = target_fpr
        self.pre = make_preprocessor(**pre_kw)
        self.det = make_detector(name, seed, n_jobs)
        self.threshold = None

    def fit(self, X_normal, X_normal_val):
        Z = self.pre.fit_transform(X_normal)
        self.det.fit(Z)
        self.threshold = calibrate_threshold(self.score(X_normal_val), self.target_fpr)
        return self

    def score(self, X):
        return self.det.score_samples(self.pre.transform(X))


def calibrate_threshold(normal_scores, target_fpr: float) -> float:
    """Smallest threshold whose alarm rate on ``normal_scores`` is <= target_fpr.

    Alarms are raised for ``score > threshold``.
    """
    s = np.asarray(normal_scores, dtype=float)
    return float(np.quantile(s, 1.0 - target_fpr, method="higher"))
