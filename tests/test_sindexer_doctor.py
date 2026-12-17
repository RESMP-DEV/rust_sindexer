"""Tests for the deploy/local/sindexer-doctor self-repair ladder."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

DOCTOR = Path(__file__).resolve().parent.parent / "deploy" / "local" / "sindexer-doctor"

FAKE_LAUNCHCTL = """#!/usr/bin/env bash
log="${FAKE_LOG:?}"
if [ "$1" = "list" ]; then
  printf '1234\\t-\\tdev.resmp.sindexer-strix-embed-tunnel\\n'
  printf '1235\\t-\\tdev.resmp.sindexer-strix-milvus-tunnel\\n'
  exit 0
fi
printf '%s\\n' "$*" >>"$log/kickstart.log"
exit 0
"""

FAKE_SSH = """#!/usr/bin/env bash
log="${FAKE_LOG:?}"
printf '%s\\n' "$*" >>"$log/ssh.log"
if [ "${SSH_EXIT:-0}" -eq 0 ]; then
  case "$*" in
    *"docker compose ps"*)
      printf '%s\\n' '{"Service":"etcd","State":"running"}'
      if [ -n "${COMPOSE_DUPLICATE_ETCD:-}" ]; then
        printf '%s\\n' '{"Service":"etcd","State":"running"}'
      fi
      printf '%s\\n' '{"Service":"minio","State":"running"}'
      if [ -z "${COMPOSE_OMIT_STANDALONE:-}" ]; then
        printf '%s\\n' '{"Service":"standalone","State":"running"}'
      fi
      ;;
  esac
fi
exit "${SSH_EXIT:-0}"
"""

FAKE_CURL = """#!/usr/bin/env bash
out=""
url=""
while [ $# -gt 0 ]; do
  case "$1" in
    -o) out="$2"; shift 2 ;;
    -w|-H|-d|--max-time) shift 2 ;;
    -s|-f|-S) shift ;;
    *) url="$1"; shift ;;
  esac
done
case "$url" in
  *:1236/v1/embeddings*)
    if [ "${EMBED_DEAD:-0}" = "1" ]; then exit 7; fi
    jq -nc '{data:[{embedding:[range(0;1536)]}]}' >"$out" || exit 7
    printf '0.010000'
    exit 0
    ;;
  *:1236/health*)
    printf '{"model":"jina-code-embeddings-1.5b","runtime":"cuda-mxfp4","device":"NVIDIA GeForce RTX 5070 Laptop GPU"}'
    exit 0
    ;;
  *) exit 7 ;;
esac
"""

FAKE_NC = """#!/usr/bin/env bash
if [ "${NC_RESULT:-open}" = "open" ]; then exit 0; else exit 1; fi
"""

FAKE_SLEEP = """#!/usr/bin/env bash
exit 0
"""

FAKE_SINDEXER = """#!/usr/bin/env bash
printf '{"collections":[{"name":"col-a","row_count":10}]}\\n'
exit 0
"""


def _setup(harness: Path) -> Path:
    fakes = harness / ".orbstack" / "bin"
    fakes.mkdir(parents=True)
    log = harness / "fakes-log"
    log.mkdir()
    for name, body in [
        ("launchctl", FAKE_LAUNCHCTL),
        ("ssh", FAKE_SSH),
        ("curl", FAKE_CURL),
        ("nc", FAKE_NC),
        ("sleep", FAKE_SLEEP),
        ("sindexer", FAKE_SINDEXER),
    ]:
        p = fakes / name
        p.write_text(body)
        p.chmod(0o755)
    local_bin = harness / ".local" / "bin"
    local_bin.mkdir(parents=True)
    s = local_bin / "sindexer"
    s.write_text(FAKE_SINDEXER)
    s.chmod(0o755)
    return log


def _run(
    harness: Path,
    log: Path,
    *args: str,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = {
        "HOME": str(harness),
        "PATH": "/usr/bin:/bin:/opt/homebrew/bin",
        "FAKE_LOG": str(log),
        "SINDEXER_DOCTOR_REPAIR_WAIT": "1",
    }
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        ["/usr/bin/env", "bash", str(DOCTOR), *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def _log_lines(harness: Path) -> list[dict]:
    log = harness / "Library" / "Logs" / "sindexer-doctor.log"
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text().splitlines() if line.strip()]


def _repair_log_lines(harness: Path) -> list[dict]:
    return [e for e in _log_lines(harness) if e.get("type") == "repair_action"]


def _write_manifest(repo: Path, collection: str = "col-a") -> None:
    manifest = repo / ".sindexer" / "index-manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({"collection_name": collection}))


def test_single_broken_reading_takes_no_action(tmp_path: Path):
    harness = tmp_path / "home"
    harness.mkdir()
    log = _setup(harness)
    res = _run(harness, log, "--watch", "--repair", extra_env={"NC_RESULT": "closed"})
    assert res.returncode == 2
    assert not (log / "kickstart.log").exists()
    ssh_log = log / "ssh.log"
    assert not ssh_log.exists() or not any(
        "systemctl" in line for line in ssh_log.read_text().splitlines()
    )
    state = json.loads((harness / ".cache" / "sindexer-doctor-repair" / "state.json").read_text())
    assert state["broken_streak"] == 1


def test_ladder_order_on_two_broken_readings(tmp_path: Path):
    harness = tmp_path / "home"
    harness.mkdir()
    log = _setup(harness)
    closed = {"NC_RESULT": "closed"}
    assert _run(harness, log, "--watch", "--repair", extra_env=closed).returncode == 2
    res = _run(harness, log, "--watch", "--repair", extra_env=closed)
    assert res.returncode == 2
    kicks = (log / "kickstart.log").read_text().splitlines()
    assert kicks[0].endswith("dev.resmp.sindexer-strix-embed-tunnel")
    assert kicks[1].endswith("dev.resmp.sindexer-strix-milvus-tunnel")
    ssh_lines = (log / "ssh.log").read_text().splitlines()
    assert any("docker compose up -d" in line for line in ssh_lines)
    assert not any("systemctl start sindexer-milvus.service" in line for line in ssh_lines)
    assert not any("restart sindexer-embed-gpu.service" in line for line in ssh_lines)
    audits = _repair_log_lines(harness)
    assert audits
    for entry in audits:
        assert set(entry) >= {"attempted", "command", "exit_code", "reprobe"}


def test_unreachable_strix_never_acts(tmp_path: Path):
    harness = tmp_path / "home"
    harness.mkdir()
    log = _setup(harness)
    assert _run(
        harness, log, "--watch", "--repair", extra_env={"NC_RESULT": "closed"}
    ).returncode == 2
    _run(
        harness,
        log,
        "--watch",
        "--repair",
        extra_env={"SSH_EXIT": "255", "NC_RESULT": "closed"},
    )
    assert not (log / "kickstart.log").exists()
    ssh_log = log / "ssh.log"
    if ssh_log.exists():
        assert not any("systemctl" in line for line in ssh_log.read_text().splitlines())


def test_rate_limit_suppresses_ladder(tmp_path: Path):
    harness = tmp_path / "home"
    harness.mkdir()
    log = _setup(harness)
    state_dir = harness / ".cache" / "sindexer-doctor-repair"
    state_dir.mkdir(parents=True)
    (state_dir / "state.json").write_text(
        json.dumps(
            {
                "broken_streak": 1,
                "ladder_failures": 0,
                "last_ladder_epoch": int(time.time()),
            }
        )
    )
    res = _run(harness, log, "--watch", "--repair", extra_env={"NC_RESULT": "closed"})
    assert res.returncode == 2
    assert not (log / "kickstart.log").exists()
    assert json.loads((state_dir / "state.json").read_text())["last_ladder_epoch"] != 0
    _run(harness, log, "--watch", "--repair", extra_env={"NC_RESULT": "closed"})
    assert not (log / "kickstart.log").exists()


def test_escalation_after_two_failed_ladders(tmp_path: Path):
    harness = tmp_path / "home"
    harness.mkdir()
    log = _setup(harness)
    broken = {"NC_RESULT": "closed"}
    _run(harness, log, "--watch", "--repair", extra_env=broken)  # streak 1
    _run(harness, log, "--watch", "--repair", extra_env=broken)  # ladder 1 -> failures 1
    state_path = harness / ".cache" / "sindexer-doctor-repair" / "state.json"
    state = json.loads(state_path.read_text())
    assert state["ladder_failures"] == 1
    state["last_ladder_epoch"] = 0
    state_path.write_text(json.dumps(state))
    _run(harness, log, "--watch", "--repair", extra_env=broken)  # streak 1
    res = _run(harness, log, "--watch", "--repair", extra_env=broken)  # ladder 2 -> escalation
    assert res.returncode == 2
    assert "ccr-worker-lease --cwd /Users/kearm/rust_sindexer --read-only" in res.stdout
    assert "--timeout-profile review" in res.stdout
    repair_dir = harness / ".cache" / "sindexer-doctor-repair"
    run_dirs = [d for d in repair_dir.glob("run-*") if d.is_dir()]
    assert len(run_dirs) == 1
    esc = json.loads((run_dirs[0] / "escalation.json").read_text())
    assert esc["ladder_failures"] == 2
    assert "never drop a collection" in esc["diagnosis_command"]
    assert esc["type"] == "escalation"


def test_embed_restart_step_runs_only_when_embed_dead(tmp_path: Path):
    harness = tmp_path / "home"
    harness.mkdir()
    log = _setup(harness)
    dead = {"EMBED_DEAD": "1"}
    _run(harness, log, "--watch", "--repair", extra_env=dead)
    _run(harness, log, "--watch", "--repair", extra_env=dead)
    ssh_lines = (log / "ssh.log").read_text().splitlines()
    assert any("restart sindexer-embed-gpu.service" in line for line in ssh_lines)
    assert not any("docker compose up -d" in line for line in ssh_lines)
    assert not any("systemctl start sindexer-milvus.service" in line for line in ssh_lines)


def test_unchanged_output_without_repair(tmp_path: Path):
    harness = tmp_path / "home"
    harness.mkdir()
    log = _setup(harness)
    res = _run(harness, log)
    assert res.returncode == 0
    assert res.stdout.startswith("status:")
    assert not (harness / ".cache" / "sindexer-doctor-repair").exists()
    res = _run(harness, log, "--watch")
    assert res.returncode == 0
    assert not (log / "kickstart.log").exists()
    lines = _log_lines(harness)
    assert len(lines) == 1
    assert lines[0]["status"] == "healthy"
    assert lines[0]["milvus_container"]["state"] == "compose-healthy"
    assert "repair_action" not in json.dumps(lines)


def test_real_index_targets_schema_is_discovered(tmp_path: Path):
    harness = tmp_path / "home"
    harness.mkdir()
    log = _setup(harness)
    repos = harness / "repos"
    indexed = repos / "indexed"
    bare = repos / "bare"
    upstream = repos / "upstream"
    memory = repos / "memory"
    for repo in (indexed, bare, upstream, memory):
        repo.mkdir(parents=True)
    for repo in (indexed, upstream, memory):
        _write_manifest(repo)

    grounding = harness / "agent-grounding" / "grounding"
    grounding.mkdir(parents=True)
    (grounding / "index-targets.json").write_text(
        json.dumps(
            {
                "generated_at": "2026-12-16T00:00:00+00:00",
                "home": str(harness),
                "active_primary": [
                    {
                        "name": "indexed",
                        "path": str(indexed),
                        "category": "own-org",
                        "scope": "active",
                    }
                ],
                "archive_projects": [
                    {
                        "name": "bare",
                        "path": str(bare),
                        "category": "own-org",
                        "scope": "archive-projects",
                    }
                ],
                "archive_retired": [],
                "reference_upstream": [
                    {
                        "name": "upstream",
                        "path": str(upstream),
                        "category": "external",
                        "scope": "archive-upstream",
                    }
                ],
                "non_git_roots": [
                    {
                        "name": "memory",
                        "path": str(memory),
                        "kind": "non-git-root",
                        "collection_hint": "sindexer",
                    }
                ],
            }
        )
    )

    res = _run(harness, log, "--json")
    assert res.returncode == 1
    assert "invalid index-targets" not in res.stderr
    assert "listed no targets" not in res.stderr
    payload = json.loads(res.stdout)
    unindexed = payload["freshness"]["unindexed"]
    assert any(
        entry["repo"] == "bare"
        and entry["repair"] == f"sindexer index '{bare}'"
        for entry in unindexed
    )
    paths = {
        entry["path"] for entry in payload["freshness"]["repos"] if "path" in entry
    }
    assert {str(indexed), str(upstream), str(memory)} <= paths
    assert payload["freshness"]["tree_unparsed"] == 0


def test_empty_or_whitespace_manifest_paths_invalidate_discovery(tmp_path: Path):
    harness = tmp_path / "home"
    harness.mkdir()
    log = _setup(harness)
    grounding = harness / "agent-grounding" / "grounding"
    grounding.mkdir(parents=True)
    (grounding / "index-targets.json").write_text(
        json.dumps({"active_primary": [{"path": ""}, {"path": "   "}]})
    )

    res = _run(harness, log, "--json")
    assert res.returncode == 1
    assert "invalid index-targets.json; falling back to tree.md" in res.stderr
    assert "listed no targets" not in res.stderr
    assert json.loads(res.stdout)["status"] == "degraded"


def test_duplicate_compose_service_does_not_replace_standalone(tmp_path: Path):
    harness = tmp_path / "home"
    harness.mkdir()
    log = _setup(harness)
    res = _run(
        harness,
        log,
        "--json",
        extra_env={"COMPOSE_DUPLICATE_ETCD": "1", "COMPOSE_OMIT_STANDALONE": "1"},
    )
    payload = json.loads(res.stdout)
    assert payload["milvus_container"]["state"] == "compose-degraded"
    assert payload["milvus_container"]["running"] == 2


def test_both_search_backends_dead_is_incomplete(tmp_path: Path):
    harness = tmp_path / "home"
    harness.mkdir()
    log = _setup(harness)
    indexed = harness / "repos" / "indexed"
    _write_manifest(indexed)
    expected = harness / ".config" / "sindexer" / "expected-repos"
    expected.parent.mkdir(parents=True, exist_ok=True)
    expected.write_text(f"{indexed}\n")
    manifest = indexed / ".sindexer" / "index-manifest.json"
    os.utime(manifest, (0, 0))
    sindexer = harness / ".local" / "bin" / "sindexer"
    sindexer.write_text(
        """#!/usr/bin/env bash
case "${1:-}" in
status) printf '{"status":"failed","collection_exists":true}' ;;
collections) printf '{"collections":[{"name":"col-a","row_count":10}]}' ;;
search)
  printf 'error: vector search failed\\n' >&2
  printf 'error: lexical search failed\\n' >&2
  exit 1
  ;;
*) exit 0 ;;
esac
"""
    )
    sindexer.chmod(0o755)

    res = _run(harness, log, "--json")
    assert res.returncode == 1
    payload = json.loads(res.stdout)
    reasons = [entry["reason"] for entry in payload["freshness"]["unindexed"]]
    assert (
        "index manifest exists but a search probe did not confirm complete retrieval"
        in reasons
    )


def test_hard_and_soft_exclusions_leave_the_fleet(tmp_path: Path):
    harness = tmp_path / "home"
    harness.mkdir()
    log = _setup(harness)
    repos = harness / "repos"
    indexed = repos / "indexed"
    bare = repos / "bare"
    isolated = repos / "isolated"
    frontend = repos / "frontend"
    for repo in (indexed, bare, isolated, frontend):
        repo.mkdir(parents=True)
    _write_manifest(indexed)
    _write_manifest(isolated, collection="c1")
    grounding = harness / "agent-grounding" / "grounding"
    grounding.mkdir(parents=True)
    _write_manifest(harness / "agent-grounding")
    (grounding / "index-targets.json").write_text(
        json.dumps(
            {
                "active_primary": [
                    {"name": "indexed", "path": str(indexed)},
                    {"name": "bare", "path": str(bare)},
                    {"name": "isolated", "path": str(isolated)},
                    {"name": "frontend", "path": str(frontend)},
                ],
                "excluded": [
                    {
                        "name": "isolated",
                        "path": str(isolated),
                        "mode": "hard",
                        "reason": "isolated lane",
                    },
                    {
                        "name": "frontend",
                        "path": str(frontend),
                        "mode": "soft",
                        "reason": "not a search target",
                    },
                ],
            }
        )
    )

    res = _run(harness, log, "--json")
    assert res.returncode == 1
    payload = json.loads(res.stdout)
    fresh = payload["freshness"]
    assert [entry["repo"] for entry in fresh["unindexed"]] == ["bare"]
    assert [entry["repo"] for entry in fresh["excluded"]] == ["isolated", "frontend"]
    assert fresh["excluded_count"] == 2
    assert fresh["hard_excluded_count"] == 1
    assert fresh["soft_excluded_count"] == 1
    assert len(fresh["exclusion_violations"]) == 1
    assert fresh["exclusion_violations"][0]["repo"] == "isolated"
    assert fresh["exclusion_violations"][0]["repair"] == f"sindexer clear '{isolated}'"
    paths = {entry.get("path") for entry in fresh["repos"]}
    assert str(isolated) not in paths
    assert str(frontend) not in paths


def test_repo_mode_reports_excluded_policy(tmp_path: Path):
    harness = tmp_path / "home"
    harness.mkdir()
    log = _setup(harness)
    isolated = harness / "repos" / "isolated"
    frontend = harness / "repos" / "frontend"
    isolated.mkdir(parents=True)
    frontend.mkdir(parents=True)
    grounding = harness / "agent-grounding" / "grounding"
    grounding.mkdir(parents=True)
    (grounding / "index-targets.json").write_text(
        json.dumps(
            {
                "active_primary": [],
                "excluded": [
                    {
                        "name": "isolated",
                        "path": str(isolated),
                        "mode": "hard",
                        "reason": "isolated lane",
                    },
                    {
                        "name": "frontend",
                        "path": str(frontend),
                        "mode": "soft",
                        "reason": "not a search target",
                    },
                ],
            }
        )
    )

    res = _run(harness, log, "--repo", str(isolated))
    assert res.returncode == 0
    payload = json.loads(res.stdout)
    assert payload["ok"] is True
    assert payload["status"] == "excluded"
    assert payload["mode"] == "hard"

    res = _run(harness, log, "--repo", str(frontend))
    assert res.returncode == 0
    payload = json.loads(res.stdout)
    assert payload["status"] == "excluded"
    assert payload["mode"] == "soft"


def test_invalid_exclusion_mode_is_a_policy_error(tmp_path: Path):
    harness = tmp_path / "home"
    harness.mkdir()
    log = _setup(harness)
    broken = harness / "repos" / "broken"
    broken.mkdir(parents=True)
    gone = harness / "repos" / "gone"
    grounding = harness / "agent-grounding" / "grounding"
    grounding.mkdir(parents=True)
    _write_manifest(harness / "agent-grounding")
    (grounding / "index-targets.json").write_text(
        json.dumps(
            {
                "active_primary": [{"name": "broken", "path": str(broken)}],
                "excluded": [
                    {
                        "name": "broken",
                        "path": str(broken),
                        "mode": "Hard",
                        "reason": "typo",
                    },
                    {
                        "name": "gone",
                        "path": str(gone),
                        "mode": "hard",
                        "reason": "deleted",
                    },
                ],
            }
        )
    )

    res = _run(harness, log, "--json")
    assert res.returncode == 1
    fresh = json.loads(res.stdout)["freshness"]
    assert fresh["invalid_excluded_count"] == 1
    assert fresh["excluded"][0]["mode"] == "invalid"
    assert fresh["exclusion_violations"][0]["reason"] == "invalid exclusion mode"
    assert fresh["unindexed_count"] == 0
    assert all(entry.get("repo") != "broken" for entry in fresh["repos"])

    res = _run(harness, log, "--repo", str(gone))
    assert res.returncode == 0
    assert json.loads(res.stdout)["status"] == "excluded"
