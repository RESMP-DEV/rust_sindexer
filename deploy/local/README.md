# Local stack operations (macOS)

Runtime entry points for the local-first deployment: the PATH wrapper every
caller goes through, the health monitor, and the watchdog LaunchAgent that
records stack health every 30 minutes. Together with `deploy/strix/` this is
the complete operational surface of a deployment; live files on the host
should be symlinks (scripts) or copies (plist) of this directory, so the
repo stays the single source of truth.

## Files

- `sindexer` — PATH wrapper (`~/.local/bin/sindexer`, with `rust-indexer`
  symlinked to it as a legacy alias). Sources `~/.context/.env` so shells,
  agents, and cron all get the same embedding endpoint and vector backend;
  variables already exported by the caller win over the profile. The binary
  itself reads only process env, so the wrapper is the only place the
  profile enters. It execs this repo's `target/release/sindexer` directly.
- `sindexer-doctor` — health monitor (`~/.local/bin/sindexer-doctor`).
  `sindexer-doctor --repo DIR` answers for one repository, in the fleet or
  not, and exits 0 only when its index is completed. Run it before building
  in a repository: a search that returns nothing from an unindexed repository
  is not evidence that nothing exists there.
  Checks the full semantic-search path: wrapper, persistent Strix CUDA
  embedding tunnel + endpoint model/runtime/device/dimension, Milvus port +
  collections + milvus tunnel agent state (the vector store itself runs on
  Strix since 2026-10-24), per-repo manifest freshness (7-day warn),
  LM Studio fallback, Strix reachability, and local cold-backup disk. Exit
  0 healthy / 1 degraded / 2 broken.
  Modes: human report, `--json`, `--watch` (append one JSON line).
  A full cycle takes ~60s (the dead LM Studio port alone eats a 10s curl
  timeout); an in-flight run is not a hang.
- `sindexer-strix-rebuild` — explicit full-rebuild entry point. Starts/checks
  the Strix RTX 5070 CUDA service, restores the embedding tunnel if needed,
  restores the Strix Milvus tunnel when its port is closed, holds a
  transient Strix sleep inhibitor, and runs `sindexer index <repo> --force`
  with a 32-chunk embedding batch. Use `--update` for the same preflight
  with incremental update semantics.
- `launchd/com.local.sindexer-doctor.plist` — watchdog agent, one doctor
  `--watch` line every 30 minutes (StartInterval 1800, RunAtLoad) appended
  to `~/Library/Logs/sindexer-doctor.log`, pruned to 2000 lines.

## Install

```sh
repo=$(pwd)   # .../deploy/local
ln -sf "$repo/sindexer"         ~/.local/bin/sindexer
ln -sf "$repo/sindexer-doctor"  ~/.local/bin/sindexer-doctor
ln -sf "$repo/sindexer-strix-rebuild" ~/.local/bin/sindexer-strix-rebuild
ln -sf sindexer                 ~/.local/bin/rust-indexer   # legacy alias
cp "$repo/launchd/com.local.sindexer-doctor.plist" ~/Library/LaunchAgents/
launchctl bootout gui/$(id -u)/com.local.sindexer-doctor 2>/dev/null
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.local.sindexer-doctor.plist
```

Scripts are symlinked so edits in the repo are live immediately; the plist
is copied because launchd parses it at load time — re-copy and re-bootstrap
after editing it.

## Conventions kept on purpose

- Paths are host-specific by design: launchd `ProgramArguments` cannot
  expand `$HOME`, so the plist carries absolute paths and must be edited
  for a different user or machine before install. The doctor's REPOS list
  is `$HOME`-relative but describes this fleet's layout; adjust it for a
  different checkout topology.
- Local scripts use `#!/usr/bin/env bash`, explicitly restore PATH for
  sanitized LaunchAgent/cron contexts, and remain Bash 3.2-compatible (no
  associative arrays, `mapfile`, or `${var,,}`).
- The doctor self-augments PATH (Homebrew, `/usr/local/bin`, OrbStack) at
  the top: launchd's default PATH lacks `timeout` (coreutils) and Homebrew
  tools, which otherwise silently degrades the endpoint and collections
  checks into false "degraded" ticks.
- The expected fleet is every owned checkout in the agent grounding tree
  (`RESMP-DEV/<repo>` under `own-org`), so a repository is not invisible
  because no list names it. The doctor's REPOS list only names roots that
  are not owned checkouts. More expected repositories can be declared on one
  machine in `~/.config/sindexer/expected-repos`, one absolute path per line.
  Fleet discovery merges `index-targets.json` with that tree and the
  declared list, deduplicating paths. A malformed, empty or partially invalid
  manifest is reported on stderr and degrades the doctor rather than silently
  shrinking the fleet.
- An expected repository with no index is a failure: the doctor reports it
  under `unindexed` with its repair (`sindexer index` or `sindexer update`)
  and exits non-zero. `deploy/local/tests/sindexer-doctor-fleet.sh` proves it.
- `index-targets.json` may carry an `excluded` group. Both `hard` and `soft`
  entries are removed from the fleet before the freshness walk, so the doctor
  never reports them as unindexed. A hard-excluded path that still has a
  manifest is reported under `exclusion_violations` with `sindexer clear` as
  the repair; the doctor never indexes or drops it. `--repo` returns
  `status: excluded` for either mode, including when the excluded path has
  been deleted. An invalid mode is reported as an exclusion violation and is
  still filtered from the fleet. Exclusion paths are matched canonically so a
  symlink alias cannot evade the check.
