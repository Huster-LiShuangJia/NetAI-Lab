"""NSL-KDD loading, attack-category mapping and download helpers.

NSL-KDD (Tavallaee et al., "A detailed analysis of the KDD CUP 99 data set",
IEEE CISDA 2009) ships two files used here:

* ``KDDTrain+.txt`` - 125,973 connection records, 22 attack types + normal;
* ``KDDTest+.txt``  - 22,544 records; it contains 17 attack types that never
  appear in the training file, which makes it a natural out-of-distribution
  test for learned detectors.

Each line has 41 features, the label and a "difficulty" score (number of the
original authors' 21 learners that classified the record correctly). The
difficulty column is dropped before modelling.

The data are never shipped with the repository; ``download()`` fetches them
and verifies the SHA-256 of both text files (see ``data/DATASETS.md``).
"""
from __future__ import annotations

import hashlib
import io
import os
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

# ---- schema -----------------------------------------------------------------
FEATURES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
]
COLUMNS = FEATURES + ["label", "difficulty"]
CATEGORICAL = ["protocol_type", "service", "flag"]
NUMERIC = [c for c in FEATURES if c not in CATEGORICAL]

# ---- attack taxonomy -------------------------------------------------------------
#: Standard 4-category mapping (DARPA 1998/99 taxonomy as used for KDD'99 and
#: NSL-KDD). ``worm`` (2 test records, absent from the original KDD'99
#: taxonomy) is put in DoS, following the most common convention.
CATEGORY_OF = {
    # Denial of service
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS",
    "smurf": "DoS", "teardrop": "DoS", "apache2": "DoS", "mailbomb": "DoS",
    "processtable": "DoS", "udpstorm": "DoS", "worm": "DoS",
    # Probing / scanning
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe", "satan": "Probe",
    "mscan": "Probe", "saint": "Probe",
    # Remote to local
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L", "multihop": "R2L",
    "phf": "R2L", "spy": "R2L", "warezclient": "R2L", "warezmaster": "R2L",
    "httptunnel": "R2L", "named": "R2L", "sendmail": "R2L",
    "snmpgetattack": "R2L", "snmpguess": "R2L", "xlock": "R2L", "xsnoop": "R2L",
    # User to root
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R",
    "rootkit": "U2R", "ps": "U2R", "sqlattack": "U2R", "xterm": "U2R",
}
CATEGORIES = ["DoS", "Probe", "R2L", "U2R"]

# ---- provenance -------------------------------------------------------------
FILES = {
    "KDDTrain+.txt": {
        "sha256": "1b86d2f957b33082081bba410fe129b475efebcc13c9014c3f447c8271aadf95",
        "size": 19109424, "rows": 125973,
    },
    "KDDTest+.txt": {
        "sha256": "fa46b0935342616aa83b7c2578db355b6a7aaabbc492248172c7a1e8b7ab8f84",
        "size": 3441513, "rows": 22544,
    },
}
#: Sources tried in order. Zip archives hold the original text files.
SOURCES = [
    {"kind": "zip", "member_prefix": "KDD/",
     "url": "https://hf-mirror.com/datasets/Mireu-Lab/NSL-KDD/resolve/main/Archives/KDD.zip",
     "sha256": "38f810a076977903668ca8398ca938e6bea44a7c93a5909495a042f4c4b5f697",
     "proxy": False},
    {"kind": "zip", "member_prefix": "KDD/",
     "url": "https://huggingface.co/datasets/Mireu-Lab/NSL-KDD/resolve/main/Archives/KDD.zip",
     "sha256": "38f810a076977903668ca8398ca938e6bea44a7c93a5909495a042f4c4b5f697",
     "proxy": True},
    {"kind": "raw", "proxy": True,
     "url": "https://raw.githubusercontent.com/Jehuty4949/NSL_KDD/master/{name}"},
]

DEFAULT_DIR = Path(__file__).resolve().parents[2] / "data" / "external" / "nsl_kdd"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _fetch(url: str, use_proxy: bool, timeout: float = 300) -> bytes:
    handlers = [] if use_proxy else [urllib.request.ProxyHandler({})]
    opener = urllib.request.build_opener(*handlers)
    req = urllib.request.Request(url, headers={"User-Agent": "netai-lab/0.1"})
    with opener.open(req, timeout=timeout) as r:
        return r.read()


def files_ok(data_dir: Path = DEFAULT_DIR) -> bool:
    data_dir = Path(data_dir)
    for name, meta in FILES.items():
        p = data_dir / name
        if not p.is_file() or sha256_bytes(p.read_bytes()) != meta["sha256"]:
            return False
    return True


def download(data_dir: Path = DEFAULT_DIR, verbose: bool = True) -> Path:
    """Fetch KDDTrain+.txt and KDDTest+.txt into ``data_dir`` and verify them.

    Mirrors are tried first without a proxy; sources marked ``proxy=True`` use
    the environment proxy settings. Raises ``RuntimeError`` if every source
    fails or a checksum does not match.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    if files_ok(data_dir):
        if verbose:
            print(f"[nsl-kdd] already present and verified in {data_dir}")
        return data_dir
    errors = []
    for src in SOURCES:
        try:
            got = {}
            if src["kind"] == "zip":
                blob = _fetch(src["url"], src["proxy"])
                if sha256_bytes(blob) != src["sha256"]:
                    raise ValueError("archive sha256 mismatch")
                with zipfile.ZipFile(io.BytesIO(blob)) as z:
                    for name in FILES:
                        got[name] = z.read(src["member_prefix"] + name)
            else:
                for name in FILES:
                    got[name] = _fetch(src["url"].format(name=name), src["proxy"])
            for name, b in got.items():
                if sha256_bytes(b) != FILES[name]["sha256"]:
                    raise ValueError(f"{name} sha256 mismatch")
            for name, b in got.items():
                tmp = data_dir / (name + ".part")
                tmp.write_bytes(b)
                os.replace(tmp, data_dir / name)
            if verbose:
                print(f"[nsl-kdd] downloaded from {src['url']}")
            return data_dir
        except Exception as e:  # try the next source
            errors.append(f"{src['url']}: {e!r}")
            if verbose:
                print(f"[nsl-kdd] source failed: {errors[-1]}")
    raise RuntimeError("all NSL-KDD sources failed:\n" + "\n".join(errors))


# ---- loading ---------------------------------------------------------------
def read_split(path) -> pd.DataFrame:
    """Read one NSL-KDD text file and add ``attack``/``category`` columns.

    ``attack`` is the raw label (``normal`` for benign traffic); ``category`` is
    one of ``normal``, ``DoS``, ``Probe``, ``R2L``, ``U2R``; ``is_attack`` is 0/1.
    """
    df = pd.read_csv(path, header=None, names=COLUMNS)
    df["label"] = df["label"].astype(str).str.strip().str.rstrip(".")
    return add_labels(df)


def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["attack"] = df["label"]
    unknown = sorted(set(df["attack"]) - set(CATEGORY_OF) - {"normal"})
    if unknown:
        raise KeyError(f"attack names without a category: {unknown}")
    df["category"] = df["attack"].map(lambda a: "normal" if a == "normal" else CATEGORY_OF[a])
    df["is_attack"] = (df["attack"] != "normal").astype(int)
    return df


def load(data_dir: Path = DEFAULT_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (KDDTrain+, KDDTest+) data frames."""
    data_dir = Path(data_dir)
    return read_split(data_dir / "KDDTrain+.txt"), read_split(data_dir / "KDDTest+.txt")


def novel_attacks(train: pd.DataFrame, test: pd.DataFrame) -> list[str]:
    """Attack types present in ``test`` but absent from ``train``."""
    seen = set(train.loc[train.is_attack == 1, "attack"])
    return sorted(set(test.loc[test.is_attack == 1, "attack"]) - seen)
