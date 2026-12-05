#!/usr/bin/env python3
"""Build the public release zip.

Stages the tree, drops machine-specific files, runs ``scripts/scrub_private.py``
over the staged copy, refuses to package anything that still looks site-private,
then writes ``NetAI-Lab_v<version>.zip`` next to the repository root.

    python tools/build_release.py --version 0.1.0

Exit status is non-zero when the leak scan finds anything, so a release cannot be
produced by accident from a tree that still contains private identifiers.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST_NAME = ROOT.name

# never shipped: version control state, caches, downloaded datasets, and the
# machine-specific environment file (host aliases, addresses, GPU UUIDs)
EXCLUDE_DIR_NAMES = {".git", "__pycache__", ".pytest_cache", ".venv", ".mypy_cache",
                     "build", "dist", ".ruff_cache", "htmlcov", ".ipynb_checkpoints"}
EXCLUDE_DIR_SUFFIXES = (".egg-info",)
EXCLUDE_PREFIXES = ("data/external", "figures/private")
EXCLUDE_FILES = {"scripts/e1.env", ".DS_Store", "coverage.xml"}

# The release is the experiment code and its figures, never a write-up. A report
# kept beside the code (report/, sections/*.tex, a compiled main.pdf) must not
# reach the public package even if someone copies it into this directory later.
FORBIDDEN_SUFFIXES = {".tex", ".docx", ".doc", ".odt", ".rtf", ".bib"}
FORBIDDEN_DIR_NAMES = {"report", "sections", "report_private", "paper"}
# PDFs are legitimate only as published figures
ALLOWED_PDF_PREFIXES = ("figures/", "assets/")

TEXT_SUFFIXES = {
    ".csv", ".json", ".log", ".txt", ".md", ".py", ".toml",
    ".cfg", ".example", ".yml", ".yaml", ".tex", ".html",
}

GENERIC_PATTERNS = [
    # loopback/unspecified and the RFC 5737 documentation ranges are placeholders,
    # not site addresses; anything else is treated as a leak
    ("IPv4", re.compile(
        r"\b(?!0\.|127\.|192\.0\.2\.|198\.51\.100\.|203\.0\.113\.)"
        r"(?:\d{1,3}\.){3}\d{1,3}\b")),
    ("GPU UUID", re.compile(r"GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-")),
    ("RoCE GID", re.compile(r"\b(?:[0-9a-fA-F]{1,4}:){15}[0-9a-fA-F]{1,4}\b")),
    # NCCL NET/IB logs: "(subnet_prefix/interface_id)", little-endian hex with the
    # IPv4-mapped node address inside
    ("NCCL GID", re.compile(r"\([0-9A-Fa-f]{1,16}/[0-9A-Fa-f]{16}\)")),
    # the scrubber now removes these; the gate must notice if it ever stops
    ("host interface", re.compile(
        r"\b(?:bond\d+(?:\.\d+)?|ens\d+[a-z]*\d*|enp\d+s\d+[a-z]*\d*|eno\d+[a-z]*\d*)\b")),
    ("NIC firmware", re.compile(r"\bfw=\d+(?:\.\d+)+")),
    ("absolute path", re.compile(r"(?:/data|/home|/Users|/mnt)/\S+")),
]


def identity_patterns(user: str, hosts: list[str]) -> list[tuple[str, re.Pattern]]:
    """Patterns for the account and host names of the machine doing the build.

    Built at run time so this file itself carries no site names.
    """
    pats: list[tuple[str, re.Pattern]] = []
    if user:
        pats.append(("user name", re.compile(re.escape(user), re.I)))
    for host in hosts:
        if host:
            pats.append(("host name", re.compile(re.escape(host), re.I)))
    return pats


def _ignore(dirpath: str, names: list[str]) -> set[str]:
    rel_dir = Path(dirpath).resolve().relative_to(ROOT)
    skipped = set()
    for name in names:
        rel = (rel_dir / name).as_posix()
        if name in EXCLUDE_DIR_NAMES or name.endswith(EXCLUDE_DIR_SUFFIXES):
            skipped.add(name)
        elif rel in EXCLUDE_FILES:
            skipped.add(name)
        elif any(rel == p or rel.startswith(p + "/") for p in EXCLUDE_PREFIXES):
            skipped.add(name)
    return skipped


def stage(dst: Path) -> Path:
    target = dst / DIST_NAME
    shutil.copytree(ROOT, target, ignore=_ignore)
    return target


def scrub(target: Path) -> None:
    script = target / "scripts" / "scrub_private.py"
    # only the measurement output needs scrubbing; running it over scripts/ would
    # rewrite the scrubber's own pattern literals
    subprocess.run(
        [sys.executable, str(script), "data"],
        cwd=target,
        check=True,
    )


def scan(target: Path, patterns: list[tuple[str, re.Pattern]]) -> list[tuple[str, int, str, str]]:
    hits = []
    for path in sorted(target.rglob("*")):
        if not path.is_file() or path.suffix not in TEXT_SUFFIXES:
            continue
        rel = path.relative_to(target).as_posix()
        try:
            text = path.read_text(errors="ignore")
        except OSError as exc:  # unreadable file: report it, do not guess
            hits.append((rel, 0, "unreadable", str(exc)))
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            for label, pattern in patterns:
                match = pattern.search(line)
                if match:
                    hits.append((rel, lineno, label, match.group(0)))
    return hits


def provenance_violations(target: Path) -> list[str]:
    """Files that must never be published: document sources, stray PDFs.

    The package ships code, data and figures. A LaTeX source or a compiled
    report next to them is a sign that private write-up material was copied
    into the release tree, so refuse rather than guess.
    """
    bad = []
    for path in sorted(target.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(target).as_posix()
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            bad.append(f"{rel}: document source")
        elif any(part in FORBIDDEN_DIR_NAMES for part in path.relative_to(target).parts[:-1]):
            bad.append(f"{rel}: inside a write-up directory")
        elif path.suffix.lower() == ".pdf" and not rel.startswith(ALLOWED_PDF_PREFIXES):
            bad.append(f"{rel}: PDF outside figures/ or assets/")
    return bad


def write_zip(target: Path, out: Path) -> tuple[int, int]:
    n_files = 0
    n_bytes = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(target.rglob("*")):
            if not path.is_file():
                continue
            arcname = path.relative_to(target.parent).as_posix()
            zf.write(path, arcname)
            n_files += 1
            n_bytes += path.stat().st_size
    return n_files, n_bytes


def _hosts(args) -> list[str]:
    """Host names to treat as private: as given, plus this machine's own."""
    hosts = list(args.host_pattern)
    # bash sets HOSTNAME but does not export it, so a child process usually sees
    # nothing there; ask the system instead of silently skipping the host check
    hostname = os.environ.get("HOSTNAME") or socket.gethostname()
    if hostname:
        hosts.append(hostname)
        hosts += [t for t in re.split(r"[-.]", hostname) if len(t) >= 4]
    return hosts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="0.1.0")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--user", default=os.environ.get("USER") or os.environ.get("USERNAME") or "",
                    help="account name treated as private (default: $USER)")
    ap.add_argument("--host-pattern", action="append", default=[],
                    help="host name or prefix treated as private; repeatable")
    ap.add_argument("--no-identity", action="store_true",
                    help="skip the user/host name patterns; for CI, where $USER is "
                         "a generic runner account rather than a private identity")
    args = ap.parse_args()
    out = args.out or ROOT.parent / f"NetAI-Lab_v{args.version}.zip"

    if args.no_identity:
        patterns = list(GENERIC_PATTERNS)
    else:
        patterns = identity_patterns(args.user, _hosts(args)) + GENERIC_PATTERNS

    with tempfile.TemporaryDirectory(prefix="netai-release-") as tmp:
        target = stage(Path(tmp))
        scrub(target)
        stray = provenance_violations(target)
        hits = scan(target, patterns)
        dropped = sorted(EXCLUDE_FILES)
        print(f"staged {sum(1 for p in target.rglob('*') if p.is_file())} files; "
              f"excluded {', '.join(dropped)}")
        if stray:
            print(f"REFUSING to build: {len(stray)} write-up files in the tree", file=sys.stderr)
            for item in stray[:20]:
                print(f"  {item}", file=sys.stderr)
        if hits:
            print(f"REFUSING to build: {len(hits)} private-looking values survived", file=sys.stderr)
            for rel, lineno, label, value in hits[:20]:
                print(f"  {rel}:{lineno}: {label}: {value}", file=sys.stderr)
        if stray or hits:
            return 1
        n_files, n_bytes = write_zip(target, out)

    print(f"wrote {out.name}: {n_files} files, {n_bytes / 1e6:.2f} MB (uncompressed), leak scan clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
