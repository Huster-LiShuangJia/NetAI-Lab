# External datasets

NetAI-Lab does not redistribute third-party data. Everything under
`data/external/` is git-ignored and recreated by a download script that checks
SHA-256 digests.

## NSL-KDD (experiment E4)

- Reference: M. Tavallaee, E. Bagheri, W. Lu, A. A. Ghorbani. "A detailed
  analysis of the KDD CUP 99 data set." IEEE Symposium on Computational
  Intelligence for Security and Defense Applications (CISDA), 2009.
  DOI 10.1109/CISDA.2009.5356528.
- Official home: Canadian Institute for Cybersecurity, University of New
  Brunswick, <https://www.unb.ca/cic/datasets/nsl.html> (download behind a
  registration form, so the script uses public copies of the same files and
  verifies them byte for byte).
- Files used (local path `data/external/nsl_kdd/`):

| File | Bytes | Records | SHA-256 |
|---|---:|---:|---|
| `KDDTrain+.txt` | 19,109,424 | 125,973 | `1b86d2f957b33082081bba410fe129b475efebcc13c9014c3f447c8271aadf95` |
| `KDDTest+.txt` | 3,441,513 | 22,544 | `fa46b0935342616aa83b7c2578db355b6a7aaabbc492248172c7a1e8b7ab8f84` |

- Sources, in the order `scripts/run_e4_download.py` tries them:
  1. Hugging Face mirror, no proxy:
     <https://hf-mirror.com/datasets/Mireu-Lab/NSL-KDD/resolve/main/Archives/KDD.zip>
     (3,380,321 bytes, SHA-256 `38f810a076977903668ca8398ca938e6bea44a7c93a5909495a042f4c4b5f697`;
     members `KDD/KDDTrain+.txt`, `KDD/KDDTest+.txt`).
  2. Same archive on <https://huggingface.co> (uses the environment proxy).
  3. GitHub raw copy: `https://raw.githubusercontent.com/Jehuty4949/NSL_KDD/master/KDDTrain+.txt`
     and `.../KDDTest+.txt` (proxy).
- Cross-check done on 2026-12-03: the two text files are byte-identical in
  three independent public copies: the archive above; `NSL-KDD.zip`
  (14,529,600 bytes, SHA-256 `95db215f1e66ea6e4b3f897a5a6ce64719d25b64fb04e94763cc0d2f35783928`)
  from <https://hf-mirror.com/datasets/hugobecerra/DATASET_NSLKDD>, which holds
  the full UNB distribution (`.txt`, `.arff`, `KDDTest-21`, `KDDTrain+_20Percent`);
  and the GitHub repository above (git blob SHA-1 `20002897…f308` for
  `KDDTrain+.txt` and `b30e8960…20d3dd` for `KDDTest+.txt`, equal to the blob
  hashes computed from the downloaded bytes). Record counts match the published
  sizes (125,973 / 22,544).
- Format: comma-separated, no header; 41 features, attack label, difficulty
  score (dropped). Column names are in `netai/ai4net/nslkdd.py`.
- Attack categories: standard DoS / Probe / R2L / U2R mapping in
  `netai/ai4net/nslkdd.py::CATEGORY_OF` (`worm`, 2 test records, is put in DoS
  by the usual convention).
- Training file: 22 attack types. Test file: 37 attack types (spy and warezclient do not occur in it), 17 of which never
  occur in training (3,750 of 12,833 test attack records, 29.2 %):
  apache2, httptunnel, mailbomb, mscan, named, processtable, ps, saint,
  sendmail, snmpgetattack, snmpguess, sqlattack, udpstorm, worm, xlock,
  xsnoop, xterm.
- Licence: distributed by UNB CIC for research use; cite the paper above.
