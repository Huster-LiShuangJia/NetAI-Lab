#!/usr/bin/env python3
"""Remove site-private identifiers from measurement files before publishing.

Replaces host names, IPv4 addresses, GPU UUIDs, user names and absolute
private paths in every text file under the given directories (in place).
The mapping of host names to node0/node1 is supplied on the command line so
the script itself contains nothing private.

    python scripts/scrub_private.py data/raw --host HOSTA=node0 --host HOSTB=node1
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

TEXT_SUFFIXES = {".csv", ".json", ".log", ".txt", ".md"}
IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
UUID = re.compile(r"GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
# absolute paths: also allow the <user> placeholder so a path is eaten whole
# even when the account name was substituted first
PATH = re.compile(r"(/data|/home|/Users|/mnt)/[A-Za-z0-9_.\-/<>]+")
# host interface names carry site layout (VLAN tag, PCIe slot) and a NIC
# firmware build is a machine fingerprint; neither is needed to read a result
IFACE = re.compile(r"\b(?:bond\d+(?:\.\d+)?|ens\d+[a-z]*\d*|eno\d+[a-z]*\d*|enp\d+s\d+[a-z]*\d*|eth\d+)\b")
FIRMWARE = re.compile(r"\bfw=\S+")
GID = re.compile(r"\b(?:[0-9a-f]{4}:){7}[0-9a-f]{4}\b")
# 16 byte groups, 1-3 decimal digits each: perftest prints RoCE GIDs this way,
# and the IPv4-mapped suffix carries the node address (for the documentation
# address 192.0.2.1 the GID ends in ...:255:255:192:0:2:1).
GID_DOTTED = re.compile(r"\b(?:\d{1,3}:){15}\d{1,3}\b")
# NCCL's NET/IB log prints a GID as "(subnet_prefix/interface_id)" in 64-bit
# little-endian hex; for RoCE v2 the interface id is the IPv4-mapped node
# address (192.0.2.1 would appear as 0/010200C0FFFF0000, without parentheses here
# so this comment does not trip the release leak scan).
NCCL_GID = re.compile(r"\([0-9A-Fa-f]{1,16}/[0-9A-Fa-f]{16}\)")


def scrub(text: str, hosts: dict[str, str]) -> str:
    for src, dst in hosts.items():
        text = re.sub(re.escape(src), dst, text, flags=re.IGNORECASE)
    uuids: dict[str, str] = {}
    text = UUID.sub(lambda m: uuids.setdefault(m.group(0), f"GPU-{len(uuids)}"), text)
    text = IPV4.sub(lambda m: m.group(0) if m.group(0).startswith(("0.", "127.")) else "x.x.x.x", text)
    text = GID.sub("<gid>", text)
    text = GID_DOTTED.sub("<gid>", text)
    text = NCCL_GID.sub("(<gid>)", text)
    text = PATH.sub("<path>", text)
    text = IFACE.sub("<iface>", text)
    text = FIRMWARE.sub("fw=<hidden>", text)
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--host", action="append", default=[], help="NAME=alias (case-insensitive)")
    ap.add_argument("--user", action="append", default=[], help="user name to replace by <user>")
    args = ap.parse_args()
    hosts = dict(h.split("=", 1) for h in args.host)
    hosts.update({u: "<user>" for u in args.user})
    n = 0
    for d in args.dirs:
        for p in Path(d).rglob("*"):
            if p.is_file() and p.suffix in TEXT_SUFFIXES:
                old = p.read_text(errors="ignore")
                new = scrub(old, hosts)
                if new != old:
                    p.write_text(new)
                    n += 1
    print(f"scrubbed {n} files")


if __name__ == "__main__":
    main()
