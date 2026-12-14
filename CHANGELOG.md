# Changelog

All notable changes to `rust_sindexer` will be documented in this file.

## [Unreleased]

### Added

- `sindexer-doctor --repo DIR`: answers for one repository, in the fleet or
  not, and exits 0 only when its index is completed and its collection exists.
- `~/.config/sindexer/expected-repos`: more expected repositories, one
  absolute path per line.
- The expected fleet is every owned checkout in the agent grounding tree
  (`RESMP-DEV/<repo>` under `own-org`), deduplicated with the doctor's REPOS
  list, so a repository cannot be invisible because no list names it.
- `deploy/local/tests/sindexer-doctor-fleet.sh`: runs the real doctor against
  a fake HOME and fails before this change.

### Fixed

- The doctor reported `healthy` while an expected repository had no index:
  a missing manifest was counted but did not lower the status, and a
  repository absent from REPOS was invisible. Both now report under
  `freshness.unindexed` with a repair and exit non-zero.

- Repo overview verb: `sindexer overview <path> [--depth N] [--tokens N]
  [--human]` — directory skeleton with per-dir file counts and dominant
  extensions from a live gitignore-aware walk over all file types and empty
  directories (the indexing walker's ignore and configured symlink semantics,
  extracted into a shared `walk_builder`; no vector backend or existing index
  needed, so it doubles as a pre-index orientation pass). Tokens are the final
  rendered output measured as bytes/4 (default 1200, 0 = unlimited); over
  budget the rendering drops a depth level, then keeps the largest depth-1
  directories by subtree size, ties alphabetical. Omitted directories,
  truncated languages, walk errors, and an impossible over-budget floor are
  reported explicitly. Compact JSON by default, `--human` for an indented
  skeleton without box-drawing art. Ordering is fully deterministic by path
  components.
- Local operations kit (`deploy/local`): the `~/.local/bin/sindexer` PATH
  wrapper (sources `~/.context/.env`, caller env wins) and the
  `sindexer-doctor` health monitor (human / `--json` / `--watch`, exit
  0/1/2), plus the 30-minute watchdog LaunchAgent plist. Includes the
  launchd-PATH hardening (Homebrew/OrbStack resolution inside the doctor)
  that ended the false "degraded" ticks logged since the watchdog's
  creation. Live host files become symlinks to this directory so the repo
  is the single source of truth.
- `sindexer-strix-rebuild <repo>` as the explicit full-rebuild command: it
  checks/starts the Strix RTX 5070 CUDA service, proves the tunnel's model,
  runtime, device, and dimension, starts local Milvus when OrbStack is
  stopped, holds a transient Strix sleep inhibitor, and runs a force index
  with a 32-chunk embedding batch. `--update` applies the same preflight to
  incremental updates.
- Strix deployment kit (`deploy/strix`): one direct CUDA MXFP4 Jina service
  on the RTX 5070, loopback-only on Strix, reached from the Mac through the
  `strix-zt` SSH identity. The retired B550 dual-GPU/nginx deployment files
  were removed; B550's old sindexer units remain inactive and disabled on the
  host. The embedding server still rejects oversized request bodies and
  individual inputs with HTTP 413 before tokenization, including streamed
  chunked bodies.

- Native CLI mode: `sindexer <verb> [args]` with `index`, `update`, `search`,
  `status`, `clear`, `collections`, `stats`, and `drop`. Verbs share the exact
  indexing/search cores with the MCP tool layer (`create_indexer_state` and
  the live-rows helpers moved from tools.rs to indexer.rs for both paths).
  Paths may be relative and are absolutized without resolving symlinks, so
  CLI and MCP modes key the same collection for the same path string;
  `clear` works on deleted paths (orphan cleanup) while `index`/`update`/
  `search`/`status` validate existence (and directory-ness for the first
  three). Output is compact JSON on stdout, including `warnings` and
  `lexical_only` for index/update. For the embedding verbs only, when
  `EMBEDDING_URL` is unset, `SINDEXER_AUTO_EMBEDDING` is not `0`, and
  127.0.0.1:1234 accepts connections, `EMBEDDING_URL` defaults to
  `http://127.0.0.1:1234/v1` — resolved before the async runtime starts.
  Usage mistakes (unknown flags, extra positionals, missing values) exit 2;
  `drop` on a missing collection reports `success:false` and exits 1. No
  arguments still launches the MCP stdio server; unknown commands error.

- Usage telemetry: every search (CLI `search` verb and MCP `search_code`
  tool, including path-validation failures) and every index/update run
  appends one best-effort JSON line to `~/.context/usage/sindexer.jsonl`
  (`SINDEXER_USAGE_LOG` overrides the path, `SINDEXER_USAGE_LOG=0`
  disables; test binaries never touch the default path). Search events
  record the measured output payload size, excerpt volume, and the on-disk
  size of the hit files; index events record files/chunks/duration. The new
  `usage` verb aggregates the log into token-savings estimates — search
  output tokens versus grep-flow baselines of reading the hit files in full
  (all hits and top hit only) — plus zero-result/error rates and per-repo
  breakdowns. `--since Nh|Nd|Nw|Ny|YYYY-MM-DD|epoch`, `--repo TEXT`, and
  `--human` filter and format the report; tokens are estimated as bytes/4
  and the methodology ships inside every report.

### Changed

- Batch vector writes use the Milvus `upsert` endpoint (parity with
  rust-indexer): retried batches replace rows for existing primary keys
  instead of duplicating them. The response parser accepts both
  `upsertCount` and `insertCount`.

### Fixed

- `sindexer-doctor -h`/`--help` now prints usage and exits 0 without touching
  the stack, so a health probe can assert liveness without asserting that a
  normally degraded stack is healthy. Removed the nonexistent `~/modelctl-rs`
  entry from the fleet list; it only incremented the `missing` counter.
- Markdown and other non-AST chunks now derive their ID from chunk content and
  position instead of a positional counter, so editing a document creates a new
  chunk ID that targeted deletes can remove instead of reusing the old primary
  key. The manifest records the chunk-identity version, so indexes built with
  the old IDs are rebuilt once instead of mixing schemes.
- The embedding deployment now pins one Strix RTX 5070 CUDA service behind a
  loopback-only SSH tunnel, while the Mac keeps Milvus and repository
  authority. Agent-visible `EMBEDDING_URL` and `OPENAI_BASE_URL` both resolve
  to the tunnel, eliminating silent fallback to a Mac model. PyTorch SDPA
  (with its CUDA FlashAttention backend) is intentional; the standalone
  `flash-attn` package is intentionally absent.
- Vector writes use the insert endpoint when all rows are intended as new data.
  Milvus implements `upsert` as delete plus insert, so the prior writer created
  one tombstone per inserted row, including during full rebuilds. Lost-response
  retries still switch to upsert to avoid duplicate primary keys.
- Incremental Milvus updates now record chunk IDs per file, delete primary keys
  that disappeared, and upsert only rows whose IDs already existed in a
  rewritten file. Previously every modified file was deleted by
  `relative_path` filter before all of its chunks were inserted again, doubling
  tombstone volume and driving recurring compaction work. Manifests without
  chunk IDs retain the old whole-file fallback for correctness, and local
  vector deletes use the same hashed primary-key representation as inserts.
- The local-embedding probe uses a 1-second connect timeout and parses the
  first JSON value from the response, so chunked transfer encoding no longer
  silently disables the auto-default embedding endpoint.
- The CLI-mode tokio runtime is dropped before `std::process::exit`, so
  destructors run on exit instead of being skipped by the direct exit call.
- Usage-log default path now falls back to `USERPROFILE` when `HOME` is
  unset, so telemetry no longer silently stays off on Windows.
- Pre-1970 `--since` dates (e.g. `1969-12-31`) clamp to match-everything
  instead of erroring as invalid `--since` values.
- The `usage` report streams the log line-by-line instead of loading it
  whole, and the MCP telemetry measures payload size without building the
  serialized string.

- `update_index` now self-heals a missing or incompatible per-codebase manifest
  or vector collection by rebuilding only that scoped index. Unrelated
  collections are never used as a fallback or removed.

### Documentation

- Restructured the README for first-time users: added a plain-language
  project description, feature highlights, prebuilt-binary installation
  instructions (GitHub Releases), a prominent Quickstart, an MCP tool
  reference table with parameters, search examples, a "Building from source
  & development" section with project layout, and a Troubleshooting & FAQ
  section covering the most common failure modes.
- Added an `examples/` directory: ready-to-edit `mcp-servers.json` configs
  (zero-config and semantic variants) and `demo.sh`, a self-contained
  end-to-end smoke test that drives the server over raw stdio JSON-RPC
  without an MCP client.
- Rewrote the README for accuracy: documented the zero-config lexical-only
  default mode and local vector store, corrected the binary name to `sindexer`
  in MCP config examples, replaced the nonexistent `LOG_LEVEL` variable with
  `RUST_LOG`, listed all eight MCP tools (including `list_collections`,
  `collection_stats`, and `drop_collection`), documented previously missing
  environment variables (`CHUNK_SIZE`, `CHUNK_OVERLAP`, `BATCH_SIZE`,
  `INDEXING_CONCURRENCY`, `EMBEDDING_RPM`, `EMBEDDING_TPM`,
  `FOLLOW_SYMLINKS`, `SINDEXER_COLLECTION_IDENTITY`), fixed MCP config file
  locations, and added an on-disk layout section. `PARALLELISM` is parsed but
  not yet wired to the walker or rayon, so it stays undocumented.


- Added separate query and passage prefix settings for task-aware embedding
  models, including calibrated Jina code embeddings.
- The binary now accepts `-h`/`--help` and `-V`/`--version`, printing usage
  and the crate version respectively. As of the native CLI mode, unknown
  arguments exit with status 2 instead of being ignored: MCP client configs
  that pass extra launch arguments must be updated (breaking).
- Added the `update_index` MCP tool for incremental-only refreshes of an
  existing compatible codebase index. It touches only changed/deleted files and
  fails instead of falling back to a full rebuild when the manifest or backing
  collection is missing or incompatible.
- Added `SINDEXER_COLLECTION_IDENTITY` so multiple hosts with different checkout
  paths can intentionally share the same Milvus collection for one codebase.
- `get_indexing_status` now reconciles idle or completed shared-collection
  status from live vector-store row counts when a host did not perform the
  indexing run, without masking failed runs as completed.
- Hardened status reconciliation so delayed Milvus stats cannot lower completed
  counters, while later higher live row counts raise all row-backed totals
  together.

### Fixed

- Updated vulnerable transitive Rust dependencies and aligned the
  `cargo-deny` advisory policy with the current configuration schema.
- Include the passage-prefix fingerprint in manifest compatibility so prefix
  changes require a full rebuild instead of mixing incompatible vectors.
- Acquire RPM and TPM capacity atomically so waiting on one bucket cannot
  consume tokens from the other; avoid prefix allocations when prefixes are
  disabled.
- Updated manifest-test helpers for the Rust 1.97 clippy rules used by CI.
- Resolved new Rust 1.97 clippy lints (collapsible if, redundant
  `.into_iter()`, manual `contains`, and an allowed too-many-arguments on an
  internal helper) so the CI lint gate passes on current stable.
- Deduplicate semantic and lexical hits by canonicalizing the backend-specific
  ID formats that Milvus and Tantivy expose for the same chunk.
- Scoped `SINDEXER_COLLECTION_IDENTITY` with `SINDEXER_COLLECTION_ROOT` and
  namespace separately indexed descendants by relative path, preventing
  AlphaHENG, its nested projects, and unrelated repositories from aliasing and
  overwriting one Milvus collection.
- Reset the exact path-scoped collection during an intentional full rebuild
  instead of relying on asynchronous per-path deletes that can leave stale
  rows or inflated statistics.
- Preserve the accepted Milvus `insertCount` when a fresh or updating Zilliz
  collection is immediately searchable but its stats endpoint reports a
  stale lower or higher row count.
- Keep a completed nonzero local status authoritative instead of inflating it
  from a stale higher shared-collection stats response after a rebuild.
- Preserve that completed nonzero accepted-insert count during a no-op
  `update_index` instead of replacing it with a lagging live stats response.
- Treat an explicitly indexed codebase as the ignore-file boundary so an
  ancestor `.contextignore` can exclude a child from an aggregate index without
  making that child project unindexable on its own.
- Disabled Tantivy's automatic lexical-index merge policy for sindexer-owned
  writers so large incremental refreshes cannot abort the MCP process with a
  merge-worker stack overflow.
- Pinned `tantivy` to `0.26.1` so the lexical-index dependency chain resolves
  to a patched `lru` release instead of the vulnerable `0.12.x` line flagged
  by Dependabot.

- Load legacy manifests without `max_file_size` as the historical 1MB default
  instead of zero, so `update_index` does not reject old compatible manifests
  solely because the manifest schema grew.
- Ignore `.sindexer`, `.rust_sindexer`, `.worktrees`, `agent_workspace`, and
  `logs` during file discovery so refreshes do not index generated metadata,
  local agent sandboxes, or runtime logs.
- Prevent forced AlphaHENG indexing runs from walking common generated or vendor
  directories, following symlinks by default, or processing files above the
  configured `MAX_FILE_SIZE`.
- Split single-line chunks on UTF-8 boundaries instead of sending oversized
  payloads to embedding providers.
- Bisect failed embedding batches and skip only chunks that remain
  unembeddable, preserving the rest of a large index rebuild without turning
  each failed provider batch into a full serial retry.
- Count Zilliz/Milvus inserts using the provider's accepted `insertCount`
  rather than attempted rows, and surface a warning when accepted vector rows
  trail generated embeddings.
- Report persisted non-idle indexing status when the in-memory MCP state is a
  stale idle placeholder, and keep MCP wrapper progress mirrors from
  overwriting completed status with zero-count startup snapshots.
