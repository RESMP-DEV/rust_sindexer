"""Contract tests for the deploy/strix/launchd SSH tunnel scripts and plists."""

from __future__ import annotations

import plistlib
from pathlib import Path

import pytest

LAUNCHD = Path(__file__).resolve().parent.parent / "deploy" / "strix" / "launchd"

REQUIRED_OPTIONS = (
    "-o ServerAliveInterval=5",
    "-o ServerAliveCountMax=3",
    "-o ConnectTimeout=8",
    "-o ConnectionAttempts=1",
    "-o TCPKeepAlive=yes",
    "-o BatchMode=yes",
    "-o ExitOnForwardFailure=yes",
    "-o ControlMaster=no",
    "-o ControlPath=none",
    "-o ControlPersist=no",
)
FORBIDDEN_SSH_FLAGS = ("-o ConnectTimeout=15", "-o ServerAliveInterval=15")


def _assert_script_contract(path: Path, port: int) -> None:
    text = path.read_text()
    for option in REQUIRED_OPTIONS:
        assert option in text, f"{path.name}: missing {option}"
    for flag in FORBIDDEN_SSH_FLAGS:
        assert flag not in text, f"{path.name}: stale {flag}"
    assert "/usr/bin/ssh -4 -NT" in text, f"{path.name}: missing -4 -NT"
    assert f"-L 127.0.0.1:{port}:127.0.0.1:{port}" in text
    assert text.rstrip().endswith("strix-zt"), f"{path.name}: host must be strix-zt"
    assert "exec /usr/bin/ssh" in text, f"{path.name}: ssh must be exec'd"


def _assert_plist_contract(path: Path, script: str) -> None:
    with path.open("rb") as fh:
        payload = plistlib.load(fh)
    assert payload["Label"] == path.stem
    assert payload["ProgramArguments"] == [f"/Users/kearm/.local/bin/{script}"]
    assert payload["RunAtLoad"] is True
    assert payload["KeepAlive"] is True
    assert payload["ThrottleInterval"] == 3, f"{path.name}: ThrottleInterval must be 3"


def test_embed_tunnel_script_matches_contract():
    _assert_script_contract(LAUNCHD / "sindexer-strix-embed-tunnel", 1236)


def test_milvus_tunnel_script_matches_contract():
    _assert_script_contract(LAUNCHD / "sindexer-strix-milvus-tunnel", 19530)


def test_embed_tunnel_plist_matches_contract():
    _assert_plist_contract(
        LAUNCHD / "dev.resmp.sindexer-strix-embed-tunnel.plist",
        "sindexer-strix-embed-tunnel",
    )


def test_milvus_tunnel_plist_matches_contract():
    _assert_plist_contract(
        LAUNCHD / "dev.resmp.sindexer-strix-milvus-tunnel.plist",
        "sindexer-strix-milvus-tunnel",
    )


def test_missing_connect_timeout_fails_script_contract(tmp_path: Path):
    source = (LAUNCHD / "sindexer-strix-embed-tunnel").read_text()
    broken = source.replace("\t-o ConnectTimeout=8 \\\n", "")
    assert broken != source, "negative control must actually remove an option"
    broken_path = tmp_path / "sindexer-strix-embed-tunnel"
    broken_path.write_text(broken)
    with pytest.raises(AssertionError, match="missing -o ConnectTimeout=8"):
        _assert_script_contract(broken_path, 1236)


def test_stale_throttle_interval_fails_plist_contract(tmp_path: Path):
    source = (LAUNCHD / "dev.resmp.sindexer-strix-embed-tunnel.plist").read_bytes()
    payload = plistlib.loads(source)
    payload["ThrottleInterval"] = 10
    broken_path = tmp_path / "dev.resmp.sindexer-strix-embed-tunnel.plist"
    broken_path.write_bytes(plistlib.dumps(payload, fmt=plistlib.FMT_XML))
    with pytest.raises(AssertionError, match="ThrottleInterval"):
        _assert_plist_contract(
            broken_path,
            "sindexer-strix-embed-tunnel",
        )
