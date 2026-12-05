#!/usr/bin/env python
"""E4: learned intrusion detection on NSL-KDD, known vs novel attack types.

Usage:  python scripts/run_e4_anomaly.py [--seeds 0 1 2] [--fpr 0.05] [--jobs 16]

Writes data/results/e4/{records.json, summary.csv, type_recall.csv,
dataset_stats.json, run_info.json}. Draw the figure with run_e4_figure.py.
"""
import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def dataset_stats(train, test, nslkdd):
    novel = nslkdd.novel_attacks(train, test)
    att = test[test.is_attack == 1]
    feats = nslkdd.FEATURES
    # Records of an attack type whose 41 features coincide with some normal
    # record: no detector working on these features can separate them.
    normal_keys = set(map(tuple, test.loc[test.is_attack == 0, feats].itertuples(index=False)))
    normal_keys |= set(map(tuple, train.loc[train.is_attack == 0, feats].itertuples(index=False)))
    collide = {}
    for t in sorted(set(att.attack)):
        rows = att.loc[att.attack == t, feats].itertuples(index=False)
        keys = [tuple(r) for r in rows]
        collide[t] = sum(k in normal_keys for k in keys) / len(keys)
    return {
        "train_records": int(len(train)), "test_records": int(len(test)),
        "train_counts_by_category": train.category.value_counts().to_dict(),
        "test_counts_by_category": test.category.value_counts().to_dict(),
        "train_attack_types": sorted(set(train.loc[train.is_attack == 1, "attack"])),
        "test_attack_types": sorted(set(att.attack)),
        "novel_attack_types": novel,
        "test_attack_records": int(len(att)),
        "test_novel_records": int(att.attack.isin(novel).sum()),
        "test_novel_by_category": att[att.attack.isin(novel)].category.value_counts().to_dict(),
        "test_counts_by_type": att.attack.value_counts().to_dict(),
        "train_counts_by_type": train.loc[train.is_attack == 1, "attack"].value_counts().to_dict(),
        "fraction_identical_to_a_normal_record": {k: v for k, v in collide.items() if v > 0},
    }


#: Known types whose test records differ most from their few training records
SHIFTED_KNOWN = ("guess_passwd", "warezmaster")


def known_breakdown(records, stats):
    """Recall on known test types, split into SHIFTED_KNOWN and the rest."""
    import pandas as pd
    cnt = stats["test_counts_by_type"]
    novel = set(stats["novel_attack_types"])
    known = [t for t in cnt if t not in novel]
    groups = {"known_other": [t for t in known if t not in SHIFTED_KNOWN],
              "known_shifted": list(SHIFTED_KNOWN)}
    rows = []
    for r in records:
        if r["split"] != "test":
            continue
        row = {"seed": r["seed"], "model": r["model"], "operating": r["operating"]}
        for g, types in groups.items():
            n = sum(cnt[t] for t in types)
            row[f"recall_{g}"] = sum(r["recall_by_type"][t] * cnt[t] for t in types) / n
            row[f"n_{g}"] = n
        rows.append(row)
    df = pd.DataFrame(rows)
    return df.groupby(["model", "operating"], sort=False).agg(
        recall_known_other=("recall_known_other", "mean"),
        recall_known_shifted=("recall_known_shifted", "mean"),
        n_known_other=("n_known_other", "first"),
        n_known_shifted=("n_known_shifted", "first")).reset_index()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--fpr", type=float, default=0.05)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "results" / "e4")
    a = ap.parse_args()
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, str(a.jobs))

    import numpy as np
    import sklearn

    from netai.ai4net import experiment, nslkdd

    data_dir = a.data or nslkdd.DEFAULT_DIR
    if not nslkdd.files_ok(data_dir):
        nslkdd.download(data_dir)
    train, test = nslkdd.load(data_dir)
    a.out.mkdir(parents=True, exist_ok=True)
    stats = dataset_stats(train, test, nslkdd)
    (a.out / "dataset_stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    print(f"novel test attack types: {len(stats['novel_attack_types'])}, "
          f"{stats['test_novel_records']}/{stats['test_attack_records']} test attack records")

    t0 = time.time()
    records = []
    for s in a.seeds:
        records += experiment.run_seed(train, test, s, target_fpr=a.fpr, n_jobs=a.jobs)
        # write after every seed so partial results survive
        (a.out / "records.json").write_text(json.dumps(records, indent=1))
    summ = experiment.aggregate(records)
    summ.to_csv(a.out / "summary.csv", index=False, float_format="%.5f")
    experiment.type_recall_table(records).to_csv(a.out / "type_recall.csv", float_format="%.4f")
    experiment.type_recall_table(records, "test", "fpr").to_csv(
        a.out / "type_recall_supervised_fpr.csv", float_format="%.4f")
    known_breakdown(records, stats).to_csv(a.out / "known_breakdown.csv", index=False,
                                           float_format="%.4f")
    info = {"seeds": a.seeds, "target_fpr": a.fpr, "jobs": a.jobs,
            "wall_seconds": round(time.time() - t0, 1),
            "python": platform.python_version(), "numpy": np.__version__,
            "scikit_learn": sklearn.__version__, "platform": platform.platform(),
            "data_sha256": {k: v["sha256"] for k, v in nslkdd.FILES.items()}}
    (a.out / "run_info.json").write_text(json.dumps(info, indent=1))

    cols = ["model", "split", "operating", "f1_mean", "f1_std", "auroc_mean", "fpr_mean",
            "recall_known_mean", "recall_novel_mean"]
    print(summ[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
