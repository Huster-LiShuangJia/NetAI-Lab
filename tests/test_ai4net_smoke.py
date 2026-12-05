"""Tiny synthetic end-to-end run of the E4 protocol (all six models)."""
import numpy as np
import pandas as pd

from netai.ai4net import experiment as E
from netai.ai4net import nslkdd as N
from netai.ai4net.models import ALL_MODELS


def synth(n_normal, attacks, seed):
    """Normal traffic around 0; each attack type shifted on its own features."""
    rng = np.random.default_rng(seed)
    rows, labels = [], []
    shift = {"neptune": (2, 9), "satan": (12, 19), "mscan": (24, 31)}
    for lab, n in [("normal", n_normal)] + list(attacks.items()):
        X = np.abs(rng.normal(0, 1, size=(n, len(N.NUMERIC))))
        if lab != "normal":
            a, b = shift[lab]
            X[:, a:b + 1] += 1000.0
        df = pd.DataFrame(X, columns=N.NUMERIC)
        df["protocol_type"] = rng.choice(["tcp", "udp"], n)
        df["service"] = rng.choice(["http", "ftp", "smtp"], n)
        df["flag"] = "SF" if lab == "normal" else rng.choice(["S0", "REJ"], n)
        df["label"] = lab
        rows.append(df)
    df = pd.concat(rows, ignore_index=True)
    df["difficulty"] = 21
    return N.add_labels(df[N.COLUMNS])


def test_smoke_protocol_runs_and_separates():
    train = synth(600, {"neptune": 200, "satan": 100}, 0)
    test = synth(300, {"neptune": 80, "satan": 40, "mscan": 60}, 1)
    recs = E.run_seed(train, test, seed=0, n_jobs=2, verbose=False)
    # 6 models x 2 splits + 4 supervised re-thresholded rows
    assert len(recs) == len(ALL_MODELS) * 2 + 4
    by = {(r["model"], r["split"], r["operating"]): r for r in recs}
    for m in ALL_MODELS:
        r = by[(m, "in_dist", "default")]
        assert r["recall_known"] > 0.9, m        # known attacks are easy here
        assert np.isnan(r["recall_novel"])        # no novel types in the hold-out
        t = by[(m, "test", "default")]
        assert 0.0 <= t["recall_novel"] <= 1.0
        assert 0.0 <= t["fpr"] <= 1.0
    for m in ("IForest", "Mahalanobis"):          # fixed ~5 % false alarms
        assert by[(m, "in_dist", "default")]["fpr"] < 0.15
        assert by[(m, "test", "default")]["recall_novel"] > 0.9   # far-off novel type
    summ = E.aggregate(recs)
    assert {"f1_mean", "f1_std", "recall_novel_mean"} <= set(summ.columns)
    tab = E.type_recall_table(recs)
    assert "mscan" in tab.index
