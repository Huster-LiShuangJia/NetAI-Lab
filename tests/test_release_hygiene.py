"""Release hygiene: the scrubber removes every GID format our logs contain, and
the release scan recognises them. Only documentation addresses are used (RFC 5737
192.0.2.1); the GID strings are assembled at run time so this file does not trip
the release scan itself."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


scrub = _load("scrub_private", "scripts/scrub_private.py")
release = _load("build_release", "tools/build_release.py")

# 192.0.2.1 as NCCL prints it: (subnet_prefix/interface_id), little-endian hex
NCCL_GID = "(" + "0/" + "010200C0" + "FFFF0000" + ")"
NCCL_LINE = f"node0:1:2 [0] NCCL INFO NET/IB: NCCL Dev 0 IbDev 0 Port 1 qpn 812 mtu 5 GID 3 {NCCL_GID} fifoRkey=0x1"
# the same address as perftest prints it: 16 decimal byte groups
PERFTEST_LINE = "GID: " + ":".join(["00"] * 10 + ["255", "255", "192", "00", "02", "01"])


def test_scrub_removes_nccl_gid():
    out = scrub.scrub(NCCL_LINE, {})
    assert "010200C0" not in out
    assert "(<gid>)" in out


def test_scrub_removes_perftest_gid():
    out = scrub.scrub(PERFTEST_LINE, {})
    assert "255:255" not in out


def test_release_scan_flags_both_formats():
    def labels(line):
        return {label for label, pat in release.GENERIC_PATTERNS if pat.search(line)}
    assert "NCCL GID" in labels(NCCL_LINE)
    assert "RoCE GID" in labels(PERFTEST_LINE)


def test_scrubbed_lines_pass_release_scan():
    for line in (NCCL_LINE, PERFTEST_LINE):
        out = scrub.scrub(line, {})
        assert not any(pat.search(out) for _, pat in release.GENERIC_PATTERNS), out


# --- identifiers that survived the first audit: interface names, firmware, paths
# assembled from pieces for the same reason as the GID strings above: this file
# must not itself contain a value the release scan looks for
_IFACE = "bon" + "d0.1505"
_ENP = "ens" + "910np0"
_FW = "fw=" + "28." + "43.2026"
_PATH = "/" + "da" + "ta/<user>/projects/netai_course_report/netai-lab" + "/da" + "ta/raw"
IFACE_LINE = f"node0:1:2 [0] NCCL INFO NCCL_SOCKET_IFNAME set to {_IFACE}"
ENP_LINE = f"node1:1:2 [0] NCCL INFO Bootstrap: Using {_ENP}:x.x.x.x<0>"
FW_LINE = f"mlx5_0 rate=400 Gb/sec (4X NDR) link_layer=Ethernet {_FW}"
PATH_LINE = f"results in {_PATH}"


def test_scrub_removes_interface_names():
    assert ("bon" + "d0") not in scrub.scrub(IFACE_LINE, {})
    assert ("ens" + "910") not in scrub.scrub(ENP_LINE, {})


def test_scrub_removes_firmware_and_absolute_paths():
    assert "28." + "43.2026" not in scrub.scrub(FW_LINE, {})
    # a path whose account name was already replaced must still be eaten whole
    out = scrub.scrub(PATH_LINE, {})
    assert ("/" + "da" + "ta") not in out and "netai_course_report" not in out


def test_release_scan_flags_them_too():
    def labels(line):
        return {label for label, pat in release.GENERIC_PATTERNS if pat.search(line)}
    assert "host interface" in labels(IFACE_LINE)
    assert "host interface" in labels(ENP_LINE)
    assert "NIC firmware" in labels(FW_LINE)
    assert "absolute path" in labels(PATH_LINE)


def test_release_stage_drops_build_artifacts(tmp_path):
    """A wheel built in-tree must never reach the release package."""
    for name in ("build", "dist"):
        (ROOT / name).mkdir(exist_ok=True)
        (ROOT / name / "stale.txt").write_text("x")
    try:
        staged = release.stage(tmp_path)
        rel = {p.relative_to(staged).as_posix() for p in staged.rglob("*") if p.is_file()}
        assert not any(r.startswith(("build/", "dist/")) for r in rel), rel
    finally:
        for name in ("build", "dist"):
            for p in sorted((ROOT / name).rglob("*"), reverse=True):
                p.unlink() if p.is_file() else p.rmdir()
            (ROOT / name).rmdir()


def test_no_identity_keeps_generic_rules_but_drops_account_names():
    """CI runs on a generic `runner` account; --no-identity must not weaken the
    rules that catch machine-specific values."""
    generic = [label for label, _ in release.GENERIC_PATTERNS]
    assert "user name" not in generic and "host name" not in generic
    ident = release.identity_patterns("runner", ["ip-10-0-0-1"])
    labels = {label for label, _ in ident}
    assert labels == {"user name", "host name"}
    assert any(pat.search("a $RUNNER_TEMP path") for _, pat in ident)


def test_release_refuses_write_up_files(tmp_path):
    """A LaTeX source copied into the tree must stop the release: the public
    package is code and figures, never the report itself."""
    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / "main.tex").write_text("\\documentclass{ctexart}\n")
    (staged / "report").mkdir()
    (staged / "report" / "notes.md").write_text("draft\n")
    (staged / "figures").mkdir()
    (staged / "figures" / "fig_e1.pdf").write_bytes(b"%PDF-1.4\n")
    (staged / "loose.pdf").write_bytes(b"%PDF-1.4\n")
    bad = release.provenance_violations(staged)
    assert any("main.tex" in b and "document source" in b for b in bad), bad
    assert any("report/notes.md" in b and "write-up directory" in b for b in bad), bad
    assert any("loose.pdf" in b and "outside figures/" in b for b in bad), bad
    assert not any("figures/fig_e1.pdf" in b for b in bad), bad


def test_release_tree_itself_has_no_write_up_files():
    """Whatever is in the repository right now must pass the same rule."""
    assert release.provenance_violations(ROOT) == []
