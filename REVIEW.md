<!-- openrabbit:review-template v1 -->
# Review rules for RESMP-DEV/rust_sindexer

## What matters

- Preserve collection isolation by canonical repository root plus backend/model/dimension identity; never allow one checkout to reuse or overwrite another repository's vectors.
- `update_index` remains incremental and refuses an implicit initial or full rebuild when the compatible manifest or collection is missing; full rebuilds stay explicit.
- CLI, protocol, file-format, and configuration compatibility is preserved unless the change explicitly migrates every supported caller.
- The binary is dual-mode: verbs run the CLI and no arguments launch newline-delimited JSON-RPC on stdio.

## Blocking

- A diff that lets a checkout reuse or overwrite another repository's vector collection.
- A diff that turns `update_index` into an implicit initial or full rebuild when its compatible manifest or collection is missing.
- A diff that changes CLI, MCP, persistence, or configuration format without a migration for every supported caller.
- A diff that adds secrets or personal environment values to tracked files.

## Accepted

- `sindexer drop` has no interactive confirmation so destructive verbs stay scriptable; a missing collection reports `success:false` with exit 1.
- CLI verbs carry no cross-process indexing guard; the MCP `is_indexing` guard is session-state based and concurrent CLI runs are a documented limitation.
- The CLI embedding auto-default probes `127.0.0.1:1234`, verifies a real response, measures dimension, honors configured URLs, and is disabled by `SINDEXER_AUTO_EMBEDDING=0`.

## Severity calibration

- **critical:** Data loss, a credential or private data leaking, a guard bypassed.
- **high:** A contract the repository depends on is broken.
- **medium:** A real gap that does not break the contract: a missing test, a missing co-change.
- **low:** Clarity and maintainability with no behavioral defect.

## Verification

- `cargo test` passes on the change; the known shared-status test is re-run in isolation before investigation.
- `cargo clippy -- -D warnings` and `cargo fmt -- --check` pass on the change.
