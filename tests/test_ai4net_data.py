"""NSL-KDD schema, attack-category mapping and loader."""
import numpy as np
import pandas as pd
import pytest

from netai.ai4net import nslkdd as N

# All 39 attack names that occur in KDDTrain+ or KDDTest+.
NSL_ATTACKS = {
    "DoS": ["apache2", "back", "land", "mailbomb", "neptune", "pod", "processtable",
            "smurf", "teardrop", "udpstorm", "worm"],
    "Probe": ["ipsweep", "mscan", "nmap", "portsweep", "saint", "satan"],
    "R2L": ["ftp_write", "guess_passwd", "httptunnel", "imap", "multihop", "named", "phf",
            "sendmail", "snmpgetattack", "snmpguess", "spy", "warezclient", "warezmaster",
            "xlock", "xsnoop"],
    "U2R": ["buffer_overflow", "loadmodule", "perl", "ps", "rootkit", "sqlattack", "xterm"],
}


def test_schema():
    assert len(N.FEATURES) == 41
    assert len(N.COLUMNS) == 43
    assert set(N.CATEGORICAL) <= set(N.FEATURES)
    assert len(N.NUMERIC) == 38


def test_standard_category_mapping():
    assert sum(len(v) for v in NSL_ATTACKS.values()) == 39
    for cat, names in NSL_ATTACKS.items():
        for n in names:
            assert N.CATEGORY_OF[n] == cat, n
    assert set(N.CATEGORY_OF) == {n for v in NSL_ATTACKS.values() for n in v}


def _write_rows(path, labels):
    rng = np.random.default_rng(0)
    lines = []
    for lab in labels:
        num = rng.integers(0, 5, size=38)
        vals = [str(num[0]), "tcp", "http", "SF"] + [str(v) for v in num[1:]]
        lines.append(",".join(vals + [lab, "21"]))
    path.write_text("\n".join(lines) + "\n")


def test_read_split_and_novel(tmp_path):
    _write_rows(tmp_path / "tr.txt", ["normal", "neptune", "satan", "normal"])
    _write_rows(tmp_path / "te.txt", ["normal", "neptune", "mscan", "snmpguess", "ps."])
    tr, te = N.read_split(tmp_path / "tr.txt"), N.read_split(tmp_path / "te.txt")
    assert list(tr["category"]) == ["normal", "DoS", "Probe", "normal"]
    assert list(te["is_attack"]) == [0, 1, 1, 1, 1]
    assert te["attack"].iloc[-1] == "ps"          # trailing dot stripped
    assert N.novel_attacks(tr, te) == ["mscan", "ps", "snmpguess"]


def test_unknown_label_raises():
    df = pd.DataFrame({"label": ["normal", "not_an_attack"]})
    with pytest.raises(KeyError):
        N.add_labels(df)


@pytest.mark.skipif(not N.files_ok(), reason="NSL-KDD not downloaded "
                    "(python scripts/run_e4_download.py)")
def test_real_files_match_published_facts():
    tr, te = N.load()
    assert len(tr) == 125973 and len(te) == 22544
    assert tr.attack.nunique() - 1 == 22 and te.attack.nunique() - 1 == 37
    nov = N.novel_attacks(tr, te)
    assert len(nov) == 17
    assert int(te.attack.isin(nov).sum()) == 3750
    assert int(tr.is_attack.sum()) == 58630 and int(te.is_attack.sum()) == 12833
