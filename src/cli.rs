//! Native CLI mode: `sindexer <verb> ...`.
//!
//! Shares the exact indexing/search cores with the MCP tool layer (state,
//! indexer, hybrid fusion, lexical index, and the live-rows helpers in
//! indexer.rs) — the verbs below are thin arg parsers around the same calls
//! the MCP wrappers make. Output is compact JSON on stdout, one object per
//! invocation, matching the MCP tool result shapes.
//!
//! CLI-only convenience: for the embedding verbs (index/update/search), when
//! EMBEDDING_URL is unset, SINDEXER_AUTO_EMBEDDING is not "0", and
//! 127.0.0.1:1234 accepts a TCP connection, EMBEDDING_URL is set to a local
//! OpenAI-compatible endpoint (LM Studio nomic-embed on this machine). The
//! probe runs once in main(), before the async runtime starts, so no env
//! mutation races worker threads.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{anyhow, Result};
use serde_json::json;
use tokio::task;

use crate::config::Config;
use crate::lexical::LexicalIndex;
use crate::mcp::hybrid::{fuse_hybrid_hits, HybridFusionOptions, HybridHit};
use crate::mcp::indexer;
use crate::mcp::state::{create_shared_state, SharedState};
use crate::overview;
use crate::types::{IndexState, IndexStatus};
use crate::usage::{self, HitMetrics, IndexLog, SearchLog};
use crate::vectordb::collection_name_from_path;

pub const VERBS: &[&str] = &[
    "index",
    "update",
    "search",
    "overview",
    "status",
    "clear",
    "collections",
    "stats",
    "drop",
    "usage",
];

const EMBEDDING_VERBS: &[&str] = &["index", "update", "search"];

/// True when `arg` names one of the CLI verbs (main uses this to pick CLI
/// mode over MCP server mode).
pub fn is_verb(arg: &str) -> bool {
    VERBS.contains(&arg)
}

pub const HELP: &str = r#"sindexer — semantic code indexing (CLI + MCP server)

USAGE:
    sindexer <verb> [args]          CLI mode (verbs below)
    sindexer                        MCP server mode (stdio JSON-RPC)

CLI VERBS:
    index <path> [--force]              Index a codebase (full build when no
                                        compatible index exists).
    update <path>                       Incrementally update changed files.
    search <path> <query> [--limit N]   Hybrid semantic+lexical search;
                                        [--ext rs,py] filters extensions;
                                        [--allow-degraded] returns surviving
                                        hits with degraded=true instead of
                                        failing when a backend is missing or
                                        failed; `--` ends flag parsing.
    search --fleet <query> [--targets-file PATH]
                                        Search every active target in
                                        index-targets.json (or PATH) in one
                                        call: one query embedding, concurrent
                                        Milvus + BM25 lookups, root-scoped RRF.
                                        [--include-root PATH] (repeatable)
                                        adds explicit roots (hard exclusions
                                        still fail closed; soft exclusions warn);
                                        [--limit N] [--ext rs,py]
                                        [--allow-degraded] as above.
    overview <path> [--depth N] [--tokens N] [--human]
                                        Repo structure at a glance: dir
                                        skeleton with per-dir file counts
                                        and dominant extensions, from a
                                        live gitignore-aware walk (same
                                        ignore/symlink rules as indexing,
                                        all file types and empty dirs).
                                        --depth N (default 2, >= 1);
                                        --tokens N (default 1200, 0 =
                                        unlimited) uses the final rendered
                                        bytes/4; it drops depth, then the
                                        smallest dirs and reports over_budget
                                        if the floor still does not fit.
                                        `--` ends flag parsing.
    status <path>                       Indexing status for a codebase.
    clear <path>                        Remove a codebase's index (the path
                                        need not exist; use it to clean up
                                        after a repo is deleted).
    collections                         List indexed collections + row counts.
    stats <collection>                  Row count for one collection.
    drop <collection>                   Permanently drop one collection
                                        (exit 1 if it did not exist).
    usage [--since SPEC] [--repo TEXT] [--human]
                                        Report usage telemetry and estimated
                                        token savings. SPEC: Nh/Nd/Nw/Ny,
                                        YYYY-MM-DD, or epoch seconds/ms.

Paths may be relative; they are absolutized against the working directory but
symlinks are NOT resolved, so CLI and MCP modes key the same collection for
the same absolute path string. Output is compact JSON on stdout, logs on
stderr. For index/update/search, when EMBEDDING_URL is unset,
SINDEXER_AUTO_EMBEDDING != 0, and 127.0.0.1:1234 accepts connections,
EMBEDDING_URL defaults to http://127.0.0.1:1234/v1; otherwise lexical-only.

Every search and index/update run appends a usage event to
~/.context/usage/sindexer.jsonl (best-effort, never fails the command);
SINDEXER_USAGE_LOG overrides the path, SINDEXER_USAGE_LOG=0 disables.

HARD/SOFT EXCLUSIONS:
    config/index-exclusions.json in agent-grounding is the authority
    (override with SINDEXER_EXCLUSIONS=<file>). A hard exclusion refuses
    index, update, search, and overview for that path. A soft exclusion
    warns and continues only because the caller named the path explicitly.
    Excluded paths are never expected by sindexer-doctor. `clear` is never
    blocked so a leaked index can be removed.

MCP MODE:
    With no arguments sindexer speaks newline-delimited JSON-RPC on stdio,
    meant to be launched by an MCP client. Set EMBEDDING_URL to enable
    semantic search, and MILVUS_URL to store vectors in Milvus/Zilliz.

OPTIONS:
    -h, --help       Print this help message and exit
    -V, --version    Print version information and exit

See README.md for the full configuration and usage reference.
"#;

/// Print a usage mistake to stderr and return the usage exit code (2).
fn usage_error(message: &str) -> Result<i32> {
    eprintln!("sindexer: {message}\nRun 'sindexer --help' for usage.");
    Ok(2)
}

/// Absolutize without resolving symlinks, so collection identity (a hash of
/// the path string) matches what an MCP client would pass for the same repo.
fn absolutize(raw: &str) -> PathBuf {
    std::path::absolute(raw).unwrap_or_else(|_| PathBuf::from(raw))
}

/// Mirror of the MCP validate_directory_path: must exist and be a directory.
fn directory_path(raw: &str) -> Result<PathBuf> {
    let path = Path::new(raw);
    if !path.exists() {
        return Err(anyhow!("Path does not exist: {raw}"));
    }
    if !path.is_dir() {
        return Err(anyhow!("Path is not a directory: {raw}"));
    }
    Ok(absolutize(raw))
}

/// Run before the async runtime starts (from main), for embedding verbs only.
/// Sync code, so the blocking connect and env mutation are both safe here.
pub fn prepare_environment(verb: &str) {
    if !EMBEDDING_VERBS.contains(&verb) {
        return;
    }
    let is_set = |key: &str| std::env::var(key).is_ok_and(|v| !v.trim().is_empty());
    // config.rs accepts OPENAI_BASE_URL as an alias for EMBEDDING_URL; an
    // explicit configuration of either must never be overridden.
    if is_set("EMBEDDING_URL") || is_set("OPENAI_BASE_URL") {
        return;
    }
    if std::env::var("SINDEXER_AUTO_EMBEDDING").is_ok_and(|v| v == "0") {
        return;
    }
    if let Some(dimension) = probe_local_embeddings() {
        std::env::set_var("EMBEDDING_URL", "http://127.0.0.1:1234/v1");
        std::env::set_var("EMBEDDING_DIMENSION", dimension.to_string());
    }
}

/// Verify 127.0.0.1:1234 is actually an embeddings endpoint and measure the
/// vector dimension, so the auto-default cannot mismatch the collection
/// schema. Best-effort: any failure means lexical-only mode (no env set).
fn probe_local_embeddings() -> Option<usize> {
    use std::io::{Read, Write};
    use std::net::{SocketAddr, TcpStream};
    let addr: SocketAddr = "127.0.0.1:1234".parse().ok()?;
    // fallback-allowed: best-effort health probe for an optional local LM
    // Studio endpoint; any connection failure means lexical-only mode.
    let mut stream = match TcpStream::connect_timeout(&addr, std::time::Duration::from_secs(1)) {
        Ok(stream) => stream,
        Err(_) => return None,
    };
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(2)));
    let _ = stream.set_write_timeout(Some(std::time::Duration::from_secs(2)));
    let body = r#"{"input":["sindexer dimension probe"]}"#;
    let request = format!(
        "POST /v1/embeddings HTTP/1.1\r\nHost: 127.0.0.1:1234\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(request.as_bytes()).ok()?;
    let mut response = String::new();
    stream.read_to_string(&mut response).ok()?;
    let payload = response.split_once("\r\n\r\n")?.1;
    // Skip the HTTP preamble by finding the JSON object start, then parse
    // exactly one JSON value so trailing chunked-transfer metadata
    // (`\r\n0\r\n\r\n`) is ignored.
    let json_start = payload.find('{')?;
    let value: serde_json::Value = serde_json::Deserializer::from_str(&payload[json_start..])
        .into_iter::<serde_json::Value>()
        .next()?
        .ok()?;
    let dimension = value
        .pointer("/data/0/embedding")
        .and_then(|array| array.as_array())
        .map(|array| array.len())?;
    if dimension == 0 {
        return None;
    }
    Some(dimension)
}

/// Per-invocation shared state built from the environment configuration.
fn shared_state() -> SharedState {
    create_shared_state(Config::from_env())
}

/// `index` verb: build or rebuild the index, print the JSON summary.
async fn cmd_index(path: &Path, force: bool) -> Result<i32> {
    let start = Instant::now();
    let state = shared_state();
    let indexer_state = indexer::create_indexer_state(&state, path);
    let outcome = indexer::index_codebase(&indexer_state, path, force).await;
    let duration_ms = start.elapsed().as_millis() as u64;
    match outcome {
        Ok(result) => {
            println!(
                "{}",
                json!({
                    "success": true,
                    "message": format!("Indexed {}", path.display()),
                    "path": path.display().to_string(),
                    "files_indexed": result.files_processed,
                    "chunks_created": result.chunks_created,
                    "lexical_only": result.lexical_only,
                    "warnings": result.warnings,
                })
            );
            usage::log_index(IndexLog {
                mode: "cli",
                verb: "index",
                repo: path,
                files_processed: Some(result.files_processed),
                chunks_created: Some(result.chunks_created),
                duration_ms,
                lexical_only: result.lexical_only,
                error: None,
                partial: None,
            });
            Ok(0)
        }
        Err(err) => {
            let message = err.to_string();
            let partial = err
                .downcast_ref::<indexer::IndexRunError>()
                .map(|run_error| run_error.progress);
            usage::log_index(IndexLog {
                mode: "cli",
                verb: "index",
                repo: path,
                files_processed: None,
                chunks_created: None,
                duration_ms,
                lexical_only: false,
                error: Some(&message),
                partial,
            });
            Err(err)
        }
    }
}

/// `update` verb: incremental refresh, print the JSON summary.
async fn cmd_update(path: &Path) -> Result<i32> {
    let start = Instant::now();
    let state = shared_state();
    let indexer_state = indexer::create_indexer_state(&state, path);
    let outcome = indexer::update_codebase_index(&indexer_state, path).await;
    let duration_ms = start.elapsed().as_millis() as u64;
    match outcome {
        Ok(result) => {
            println!(
                "{}",
                json!({
                    "success": true,
                    "message": format!("Updated {}", path.display()),
                    "path": path.display().to_string(),
                    "files_indexed": result.files_processed,
                    "chunks_created": result.chunks_created,
                    "lexical_only": result.lexical_only,
                    "warnings": result.warnings,
                })
            );
            usage::log_index(IndexLog {
                mode: "cli",
                verb: "update",
                repo: path,
                files_processed: Some(result.files_processed),
                chunks_created: Some(result.chunks_created),
                duration_ms,
                lexical_only: result.lexical_only,
                error: None,
                partial: None,
            });
            Ok(0)
        }
        Err(err) => {
            let message = err.to_string();
            let partial = err
                .downcast_ref::<indexer::IndexRunError>()
                .map(|run_error| run_error.progress);
            usage::log_index(IndexLog {
                mode: "cli",
                verb: "update",
                repo: path,
                files_processed: None,
                chunks_created: None,
                duration_ms,
                lexical_only: false,
                error: Some(&message),
                partial,
            });
            Err(err)
        }
    }
}

/// `search` verb: hybrid semantic+lexical search, print fused hits as JSON.
async fn cmd_search(
    path: &Path,
    query: &str,
    limit: usize,
    extensions: Vec<String>,
    allow_degraded: bool,
) -> Result<i32> {
    crate::exclusions::check_access(path, "search")?;
    let start = Instant::now();
    let outcome = perform_search(path, query, limit, extensions, allow_degraded).await;
    let duration_ms = start.elapsed().as_millis() as u64;
    match outcome {
        Ok((payload, metrics)) => {
            let output_bytes = payload.len();
            println!("{payload}");
            usage::log_search(SearchLog {
                mode: "cli",
                repo: path,
                query,
                limit,
                duration_ms,
                metrics,
                output_bytes,
                error: None,
                fleet: None,
            });
            Ok(0)
        }
        Err(err) => {
            let message = err.to_string();
            usage::log_search(SearchLog {
                mode: "cli",
                repo: path,
                query,
                limit,
                duration_ms,
                metrics: HitMetrics::default(),
                output_bytes: 0,
                error: Some(&message),
                fleet: None,
            });
            Err(err)
        }
    }
}

/// The search core without output or telemetry: returns the serialized
/// stdout payload plus the hit measurements for the usage log.
async fn perform_search(
    path: &Path,
    query: &str,
    limit: usize,
    extensions: Vec<String>,
    allow_degraded: bool,
) -> Result<(String, HitMetrics)> {
    let state = shared_state();
    let collection = collection_name_from_path(path);

    let vector_hits = if state.embedder.is_enabled() {
        match state.search(&collection, query, limit).await {
            Ok(results) => BackendState::Available(
                results
                    .into_iter()
                    .map(|result| HybridHit {
                        chunk: result.chunk,
                        score: result.score,
                    })
                    .collect::<Vec<_>>(),
            ),
            Err(err) => BackendState::Failed(err),
        }
    } else {
        BackendState::Disabled
    };

    let lexical_path = path.to_path_buf();
    let lexical_query = query.to_string();
    let lexical_hits =
        match task::spawn_blocking(move || -> anyhow::Result<Option<Vec<HybridHit>>> {
            if !LexicalIndex::exists(&lexical_path)? {
                return Ok(None);
            }
            let lexical_index = LexicalIndex::open(&lexical_path)?;
            let mut hits = lexical_index.search(&lexical_query, limit)?;
            for hit in &mut hits {
                if hit.chunk.file_path.as_os_str().is_empty() {
                    hit.chunk.file_path = lexical_path.join(&hit.chunk.relative_path);
                }
            }
            Ok(Some(hits))
        })
        .await
        {
            Ok(Ok(Some(hits))) => BackendState::Available(hits),
            Ok(Ok(None)) => BackendState::Disabled,
            Ok(Err(err)) => BackendState::Failed(err.context("lexical search failed")),
            Err(err) => BackendState::Failed(anyhow!("failed to join lexical search task: {err}")),
        };

    let options = HybridFusionOptions {
        limit,
        extension_filter: extensions,
    };
    let combined =
        combine_backend_hits(vector_hits, lexical_hits, query, &options, allow_degraded)?;
    let metrics = usage::measure_hits(path, &combined.hits);
    let results: Vec<serde_json::Value> = combined
        .hits
        .into_iter()
        .map(|hit| {
            json!({
                "content": hit.chunk.content,
                "end_line": hit.chunk.end_line,
                "file_path": hit.chunk.file_path.display().to_string(),
                "language": hit.chunk.language,
                "relative_path": hit.chunk.relative_path,
                "score": hit.score,
                "start_line": hit.chunk.start_line,
            })
        })
        .collect();
    Ok((
        json!({
            "count": results.len(),
            "degraded": combined.degraded,
            "backend_errors": combined.backend_errors,
            "results": results,
        })
        .to_string(),
        metrics,
    ))
}

/// `search --fleet`: resolve targets, run one-call fleet hybrid search, print
/// compact JSON, and append a best-effort usage event.
async fn cmd_fleet_search(
    query: &str,
    limit: usize,
    extensions: Vec<String>,
    targets_file: Option<PathBuf>,
    include_roots: &[PathBuf],
    allow_degraded: bool,
) -> Result<i32> {
    let state = shared_state();
    let start = Instant::now();
    let outcome = crate::fleet::search(
        &state,
        query,
        limit,
        &extensions,
        targets_file.as_deref(),
        include_roots,
        allow_degraded,
    )
    .await;
    let duration_ms = start.elapsed().as_millis() as u64;
    match outcome {
        Ok(fleet_results) => {
            let payload = serde_json::to_string(&fleet_results)?;
            println!("{payload}");
            usage::log_search(SearchLog {
                mode: "cli",
                repo: Path::new("<fleet>"),
                query,
                limit,
                duration_ms,
                metrics: crate::fleet::measure_fleet_hits(&fleet_results.results),
                output_bytes: payload.len(),
                error: None,
                fleet: Some(usage::FleetLog::from_results(&fleet_results)),
            });
            Ok(0)
        }
        Err(err) => {
            let message = err.to_string();
            let fleet = err
                .downcast_ref::<crate::fleet::FleetSearchError>()
                .map(usage::FleetLog::from_error);
            usage::log_search(SearchLog {
                mode: "cli",
                repo: Path::new("<fleet>"),
                query,
                limit,
                duration_ms,
                metrics: HitMetrics::default(),
                output_bytes: 0,
                error: Some(&message),
                fleet,
            });
            Err(err)
        }
    }
}

/// Backend state used by the shared fail-closed search combiner. `Disabled`
/// means the backend was not configured or its index is absent; `Failed`
/// means it was expected to answer but errored.
pub(crate) enum BackendState {
    Disabled,
    Failed(anyhow::Error),
    Available(Vec<HybridHit>),
}

impl BackendState {
    pub(crate) fn hit_count(&self) -> usize {
        match self {
            Self::Available(hits) => hits.len(),
            Self::Disabled | Self::Failed(_) => 0,
        }
    }
}

#[derive(Debug)]
pub(crate) struct CombinedBackendHits {
    pub hits: Vec<HybridHit>,
    pub degraded: bool,
    pub backend_errors: Vec<String>,
}

/// Fail-closed search combination for the two backends. By default any
/// `Failed` or `Disabled` backend aborts with a structured error; with
/// `allow_degraded`, a surviving `Available` backend answers and every
/// failed/disabled backend is reported. If neither backend is available the
/// search always fails.
pub(crate) fn combine_backend_hits(
    vector_hits: BackendState,
    lexical_hits: BackendState,
    query: &str,
    options: &HybridFusionOptions,
    allow_degraded: bool,
) -> Result<CombinedBackendHits> {
    match (vector_hits, lexical_hits) {
        (BackendState::Available(vector), BackendState::Available(lexical)) => {
            Ok(CombinedBackendHits {
                hits: fuse_hybrid_hits(query, vector, lexical, options),
                degraded: false,
                backend_errors: Vec::new(),
            })
        }
        (BackendState::Available(vector), other) => {
            let errors = vec![backend_unavailable("lexical", other)];
            if !allow_degraded {
                return Err(anyhow!("search failed: {}", errors.join("; ")));
            }
            Ok(CombinedBackendHits {
                hits: fuse_hybrid_hits(query, vector, Vec::new(), options),
                degraded: true,
                backend_errors: errors,
            })
        }
        (other, BackendState::Available(lexical)) => {
            let errors = vec![backend_unavailable("vector", other)];
            if !allow_degraded {
                return Err(anyhow!("search failed: {}", errors.join("; ")));
            }
            Ok(CombinedBackendHits {
                hits: fuse_hybrid_hits(query, Vec::new(), lexical, options),
                degraded: true,
                backend_errors: errors,
            })
        }
        (BackendState::Failed(vector_err), BackendState::Failed(lexical_err)) => Err(anyhow!(
            "search failed: both vector and lexical backends are unavailable; \
             vector: {vector_err}; lexical: {lexical_err}"
        )),
        (BackendState::Disabled, BackendState::Failed(err)) => Err(anyhow!(
            "search failed: embeddings are disabled and the lexical index is unavailable: {err}"
        )),
        (BackendState::Failed(err), BackendState::Disabled) => Err(anyhow!(
            "search failed: vector search is unavailable and no lexical index exists: {err}"
        )),
        (BackendState::Disabled, BackendState::Disabled) => Err(anyhow!(
            "search failed: embeddings are disabled and no lexical index exists"
        )),
    }
}

fn backend_unavailable(backend: &str, state: BackendState) -> String {
    match state {
        BackendState::Failed(err) => format!("{backend} backend failed: {err}"),
        BackendState::Disabled => format!("{backend} backend disabled"),
        BackendState::Available(_) => format!("{backend} backend unavailable"),
    }
}

/// `overview` verb: repo structure at a glance, JSON by default.
async fn cmd_overview(path: &Path, depth: usize, token_budget: usize, human: bool) -> Result<i32> {
    crate::exclusions::check_access(path, "overview")?;
    let walk_path = path.to_path_buf();
    let follow_links = Config::from_env().follow_symlinks;
    let result = task::spawn_blocking(move || {
        overview::overview(&walk_path, depth, token_budget, human, follow_links)
    })
    .await
    .map_err(|err| anyhow!("failed to join overview task: {err}"))??;
    if human {
        println!("{}", overview::render_human(&result));
    } else {
        println!("{}", overview::render_json(&result));
    }
    Ok(0)
}

/// Build the JSON payload emitted by `sindexer status`.
///
/// Leaves `.sindexer/index-status.json` untouched. When the vector store
/// confirms the backing collection is absent (`Some(false)`), adds
/// `"collection_exists": false` and overrides a `completed` status to
/// `"missing_collection"` (with `"collection": collection`). When the probe
/// errors (`None`), preserves the local status without `"collection_exists"`.
/// Every probe failure is recorded in the `"probe_errors"` array so backend
/// errors are never hidden.
fn status_response_json(
    status: &IndexStatus,
    collection: &str,
    collection_exists: Option<bool>,
    probe_errors: &[String],
) -> Result<serde_json::Value> {
    let mut payload = serde_json::to_value(status)?;
    if let Some(obj) = payload.as_object_mut() {
        obj.insert("probe_errors".to_string(), json!(probe_errors));
    }
    if let Some(exists) = collection_exists {
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("collection_exists".to_string(), json!(exists));
            if !exists && status.status == IndexState::Completed {
                obj.insert("status".to_string(), json!("missing_collection"));
                obj.insert("collection".to_string(), json!(collection));
            }
        }
    }
    Ok(payload)
}

async fn resolve_status_json(state: &SharedState, path: &Path) -> Result<serde_json::Value> {
    let mut status = state.get_status(path);
    let collection = collection_name_from_path(path);
    let mut probe_errors: Vec<String> = Vec::new();
    if indexer::should_request_live_rows(&status) {
        let requested_from_idle = status.status == IndexState::Idle;
        match state.vector_store.collection_stats(&collection).await {
            Ok(stats) => {
                let live_rows = indexer::checked_live_row_count(stats.row_count);
                status = state.get_status(path);
                if live_rows > 0
                    && indexer::can_apply_live_rows(&status, requested_from_idle)
                    && (status.vectors_inserted < live_rows
                        || status.embeddings_generated < live_rows
                        || status.total_chunks < live_rows
                        || status.status == IndexState::Idle)
                {
                    status.vectors_inserted = status.vectors_inserted.max(live_rows);
                    status.embeddings_generated = status.embeddings_generated.max(live_rows);
                    status.total_chunks = status.total_chunks.max(live_rows);
                    status.status = IndexState::Completed;
                    state.set_status(path.to_path_buf(), status.clone());
                }
            }
            Err(err) => {
                probe_errors.push(format!("collection_stats failed for {collection}: {err}"));
            }
        }
    }
    let collection_exists = match state.vector_store.has_collection(&collection).await {
        Ok(exists) => Some(exists),
        Err(err) => {
            probe_errors.push(format!("has_collection failed for {collection}: {err}"));
            None
        }
    };
    status_response_json(&status, &collection, collection_exists, &probe_errors)
}

/// `status` verb: index status with live-rows reconciliation and collection existence check, as JSON.
async fn cmd_status(path: &Path) -> Result<i32> {
    if let Some(payload) = crate::exclusions::status_payload(path)? {
        println!("{}", serde_json::to_string(&payload)?);
        return Ok(0);
    }
    let state = shared_state();
    let payload = resolve_status_json(&state, path).await?;
    println!("{}", serde_json::to_string(&payload)?);
    Ok(0)
}

/// `clear` verb: drop the vector collection and lexical index for a path and
/// reset its status.
async fn cmd_clear(path: &Path) -> Result<i32> {
    let state = shared_state();
    let collection_name = collection_name_from_path(path);
    let had_collection = state.vector_store.has_collection(&collection_name).await?;
    if had_collection {
        state.vector_store.drop_collection(&collection_name).await?;
    }
    state.set_status(path.to_path_buf(), IndexStatus::default());
    let _ = state.manifest_store.clear_status(path);
    state.indexing_status.remove(path);
    let lexical_path = path.to_path_buf();
    task::spawn_blocking(move || -> anyhow::Result<()> {
        let lexical_index = LexicalIndex::create(&lexical_path)?;
        lexical_index.clear()?;
        Ok(())
    })
    .await
    .map_err(|err| anyhow!("failed to join lexical clear task: {err}"))?
    .map_err(|err| anyhow!("failed to clear lexical index: {err}"))?;
    println!(
        "{}",
        json!({
            "success": true,
            "message": if had_collection {
                format!("Cleared index for {}", path.display())
            } else {
                format!("No index existed for {}; status reset to idle", path.display())
            },
            "path": path.display().to_string(),
        })
    );
    Ok(0)
}

/// `collections` verb: list vector collections with row counts.
async fn cmd_collections() -> Result<i32> {
    let state = shared_state();
    let names = state.vector_store.list_collections().await?;
    let mut collections = Vec::with_capacity(names.len());
    for name in &names {
        let row_count = state
            .vector_store
            .collection_stats(name)
            .await
            .map_err(|err| anyhow!("failed to read stats for collection {name}: {err}"))?
            .row_count;
        collections.push(json!({ "name": name, "row_count": row_count }));
    }
    println!(
        "{}",
        json!({ "collections": collections, "count": names.len() })
    );
    Ok(0)
}

/// `stats` verb: row count for one collection.
async fn cmd_stats(collection: &str) -> Result<i32> {
    let state = shared_state();
    let stats = state.vector_store.collection_stats(collection).await?;
    println!(
        "{}",
        json!({ "collection_name": collection, "row_count": stats.row_count })
    );
    Ok(0)
}

/// `drop` verb: permanently drop one collection; exit 1 when it is missing.
async fn cmd_drop(collection: &str) -> Result<i32> {
    let state = shared_state();
    let exists = state.vector_store.has_collection(collection).await?;
    if !exists {
        // Data parity with the MCP tool, but a CLI exit code must be
        // detectable in scripts: report the miss and fail.
        println!(
            "{}",
            json!({
                "success": false,
                "message": format!("Collection '{collection}' does not exist"),
                "collection_name": collection,
            })
        );
        return Ok(1);
    }
    state.vector_store.drop_collection(collection).await?;
    println!(
        "{}",
        json!({
            "success": true,
            "message": format!("Dropped collection '{collection}'"),
            "collection_name": collection,
        })
    );
    Ok(0)
}

async fn cmd_usage(rest: &[&String]) -> Result<i32> {
    let mut since: Option<String> = None;
    let mut repo: Option<String> = None;
    let mut human = false;
    let mut iter = rest.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--since" => {
                let Some(value) = iter.next() else {
                    return usage_error("--since needs a value");
                };
                since = Some((*value).clone());
            }
            "--repo" => {
                let Some(value) = iter.next() else {
                    return usage_error("--repo needs a value");
                };
                repo = Some((*value).clone());
            }
            "--human" => human = true,
            other => {
                return usage_error(&format!(
                    "usage takes --since/--repo/--human, got '{other}'"
                ));
            }
        }
    }
    let since_ms = match since.as_deref() {
        None => None,
        Some(spec) => match usage::parse_since(spec, usage::now_ms()) {
            Some(bound) => Some(bound),
            None => {
                return usage_error(&format!(
                    "invalid --since value '{spec}' (expected Nh/Nd/Nw/Ny, YYYY-MM-DD, or epoch)"
                ));
            }
        },
    };
    let filter = usage::UsageFilter {
        since_ms,
        since_spec: since,
        repo_contains: repo,
    };
    let report = usage::report_json(&filter);
    if human {
        println!("{}", usage::render_human(&report));
    } else {
        println!("{report}");
    }
    Ok(0)
}

/// Entry point for CLI mode. `args` excludes the program name and starts with
/// a verb. Returns the process exit code. Usage mistakes return Ok(2);
/// runtime failures propagate as Err (exit 1 in main).
pub async fn run(args: &[String]) -> Result<i32> {
    let mut iter = args.iter();
    let verb = iter.next().ok_or_else(|| anyhow!("missing verb"))?.as_str();
    let rest: Vec<&String> = iter.collect();

    match verb {
        "index" | "update" => {
            let mut path: Option<String> = None;
            let mut force = false;
            for arg in &rest {
                if arg.as_str() == "--force" {
                    if verb == "update" {
                        return usage_error("update takes no --force flag");
                    }
                    force = true;
                } else if arg.starts_with("--") {
                    return usage_error(&format!("unknown flag '{arg}' for {verb}"));
                } else if path.is_none() {
                    path = Some((*arg).clone());
                } else {
                    return usage_error(&format!("{verb} takes exactly one <path>"));
                }
            }
            let Some(path) = path else {
                return usage_error(&format!("{verb} takes <path>"));
            };
            let resolved = directory_path(&path)?;
            if verb == "index" {
                cmd_index(&resolved, force).await
            } else {
                cmd_update(&resolved).await
            }
        }
        "search" => {
            let mut fleet = false;
            let mut allow_degraded = false;
            let mut targets_file: Option<String> = None;
            let mut include_roots: Vec<String> = Vec::new();
            let mut positionals: Vec<String> = Vec::new();
            let mut limit = 10usize;
            let mut extensions: Vec<String> = Vec::new();
            let mut end_of_flags = false;
            let mut index = 0;
            while index < rest.len() {
                let arg = rest[index].as_str();
                if !end_of_flags && arg == "--" {
                    end_of_flags = true;
                } else if !end_of_flags && arg == "--fleet" {
                    fleet = true;
                } else if !end_of_flags && arg == "--allow-degraded" {
                    allow_degraded = true;
                } else if !end_of_flags && arg == "--targets-file" {
                    index += 1;
                    let Some(value) = rest.get(index) else {
                        return usage_error("--targets-file needs a value");
                    };
                    if targets_file.replace((*value).clone()).is_some() {
                        return usage_error("--targets-file may be passed only once");
                    }
                } else if !end_of_flags && arg == "--include-root" {
                    index += 1;
                    let Some(value) = rest.get(index) else {
                        return usage_error("--include-root needs a value");
                    };
                    include_roots.push((*value).clone());
                } else if !end_of_flags && (arg == "--limit" || arg == "-l") {
                    index += 1;
                    let Some(value) = rest.get(index) else {
                        return usage_error("--limit needs a value");
                    };
                    let parsed: usize = match value.parse() {
                        Ok(parsed) => parsed,
                        Err(_) => {
                            return usage_error(&format!("invalid --limit value '{value}'"));
                        }
                    };
                    limit = parsed;
                    if limit == 0 {
                        return usage_error("--limit must be > 0");
                    }
                } else if !end_of_flags && (arg == "--ext" || arg == "-e") {
                    index += 1;
                    let Some(value) = rest.get(index) else {
                        return usage_error("--ext needs a value");
                    };
                    extensions.extend(
                        value
                            .split(',')
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(str::to_string),
                    );
                } else if !end_of_flags && arg.starts_with('-') && arg.len() > 1 {
                    return usage_error(&format!("unknown flag '{arg}'"));
                } else {
                    positionals.push(arg.to_string());
                }
                index += 1;
            }

            if fleet {
                let [query] = positionals.as_slice() else {
                    return usage_error("fleet search takes <query>");
                };
                let targets_file = targets_file.map(PathBuf::from);
                let include_roots: Vec<PathBuf> = include_roots.iter().map(PathBuf::from).collect();
                return cmd_fleet_search(
                    query,
                    limit,
                    extensions,
                    targets_file,
                    &include_roots,
                    allow_degraded,
                )
                .await;
            }

            if targets_file.is_some() {
                return usage_error("--targets-file requires --fleet");
            }
            if !include_roots.is_empty() {
                return usage_error("--include-root requires --fleet");
            }
            let [path, query] = positionals.as_slice() else {
                return usage_error("search takes <path> <query>");
            };
            // Parity with the MCP tool: validation failures are logged as
            // error searches too (they measure fallback-to-grep incidents).
            let resolved = match directory_path(path) {
                Ok(resolved) => resolved,
                Err(err) => {
                    let message = err.to_string();
                    usage::log_search(SearchLog {
                        mode: "cli",
                        repo: Path::new(path),
                        query,
                        limit,
                        duration_ms: 0,
                        metrics: HitMetrics::default(),
                        output_bytes: 0,
                        error: Some(&message),
                        fleet: None,
                    });
                    return Err(err);
                }
            };
            cmd_search(&resolved, query, limit, extensions, allow_degraded).await
        }
        "overview" => {
            let mut path: Option<String> = None;
            let mut depth = 2usize;
            let mut token_budget = overview::DEFAULT_TOKEN_BUDGET;
            let mut human = false;
            let mut end_of_flags = false;
            let mut index = 0;
            while index < rest.len() {
                let arg = rest[index].as_str();
                match arg {
                    "--" if !end_of_flags => end_of_flags = true,
                    "--depth" | "--tokens" if !end_of_flags => {
                        let flag = arg;
                        index += 1;
                        let Some(value) = rest.get(index) else {
                            return usage_error(&format!("{flag} needs a value"));
                        };
                        let parsed: usize = match value.parse() {
                            Ok(parsed) => parsed,
                            Err(_) => {
                                return usage_error(&format!("invalid {flag} value '{value}'"));
                            }
                        };
                        if flag == "--depth" {
                            if parsed == 0 {
                                return usage_error("--depth must be >= 1");
                            }
                            depth = parsed;
                        } else {
                            token_budget = parsed;
                        }
                    }
                    "--human" if !end_of_flags => human = true,
                    other if !end_of_flags && other.starts_with('-') && other.len() > 1 => {
                        return usage_error(&format!("unknown flag '{other}' for overview"));
                    }
                    other if path.is_none() => path = Some(other.to_string()),
                    _ => return usage_error("overview takes exactly one <path>"),
                }
                index += 1;
            }
            let Some(path) = path else {
                return usage_error("overview takes <path>");
            };
            let resolved = directory_path(&path)?;
            cmd_overview(&resolved, depth, token_budget, human).await
        }
        "status" | "clear" => {
            if rest.len() != 1 {
                return usage_error(&format!("{verb} takes exactly one <path>"));
            }
            let raw = rest[0];
            if verb == "status" {
                // Mirror of the MCP tool: status requires the path to exist.
                if !Path::new(raw).exists() {
                    return Err(anyhow!("Path does not exist: {raw}"));
                }
                cmd_status(&absolutize(raw)).await
            } else {
                // Mirror of the MCP tool: clear must work for deleted repos
                // (orphan cleanup), so no existence check here.
                cmd_clear(&absolutize(raw)).await
            }
        }
        "collections" => {
            if !rest.is_empty() {
                return usage_error("collections takes no arguments");
            }
            cmd_collections().await
        }
        "stats" | "drop" => {
            if rest.len() != 1 || rest[0].starts_with("--") {
                return usage_error(&format!("{verb} takes exactly one <collection>"));
            }
            let collection = rest[0];
            if verb == "stats" {
                cmd_stats(collection).await
            } else {
                cmd_drop(collection).await
            }
        }
        "usage" => cmd_usage(&rest).await,
        _ => usage_error(&format!("unknown verb '{verb}'")),
    }
}

#[cfg(test)]
mod tests {
    use super::{combine_backend_hits, run, BackendState};
    use crate::mcp::hybrid::{HybridFusionOptions, HybridHit};
    use crate::types::CodeChunk;

    /// Build a `Vec<String>` argument vector for `run`.
    fn args(parts: &[&str]) -> Vec<String> {
        parts.iter().map(|part| part.to_string()).collect()
    }

    fn hit_at(content: &str, relative_path: &str, score: f32) -> HybridHit {
        HybridHit {
            chunk: CodeChunk {
                id: content.to_string(),
                content: content.to_string(),
                file_path: "/repo/src/a.rs".into(),
                relative_path: relative_path.into(),
                start_line: 1,
                end_line: 2,
                language: "rust".into(),
            },
            score,
        }
    }

    fn hit(content: &str) -> HybridHit {
        hit_at(content, "src/a.rs", 1.0)
    }

    fn options() -> HybridFusionOptions {
        HybridFusionOptions {
            limit: 10,
            extension_filter: Vec::new(),
        }
    }

    fn filtered_options() -> HybridFusionOptions {
        HybridFusionOptions {
            limit: 1,
            extension_filter: vec!["rs".to_string()],
        }
    }

    fn rust_and_python_hits() -> (HybridHit, HybridHit) {
        (
            hit_at("rust", "src/lib.rs", 2.0),
            hit_at("python", "src/lib.py", 1.0),
        )
    }

    /// Negative control: a failed lexical reader fails closed by default.
    #[test]
    fn lexical_failure_fails_closed_by_default() {
        let err = combine_backend_hits(
            BackendState::Available(vec![hit("vector")]),
            BackendState::Failed(anyhow::anyhow!("index reader locked")),
            "q",
            &options(),
            false,
        )
        .unwrap_err();
        assert!(err.to_string().contains("lexical backend failed"));
        assert!(err.to_string().contains("index reader locked"));
    }

    /// Explicit opt-in returns vector hits with degraded=true.
    #[test]
    fn lexical_failure_degrades_only_when_opted_in() {
        let combined = combine_backend_hits(
            BackendState::Available(vec![hit("vector")]),
            BackendState::Failed(anyhow::anyhow!("index reader locked")),
            "q",
            &options(),
            true,
        )
        .unwrap();
        assert_eq!(combined.hits.len(), 1);
        assert_eq!(combined.hits[0].chunk.content, "vector");
        assert!(combined.degraded);
        assert_eq!(combined.backend_errors.len(), 1);
        assert!(combined.backend_errors[0].contains("index reader locked"));
    }

    /// Negative control: a failed vector backend fails closed by default.
    #[test]
    fn vector_failure_fails_closed_by_default() {
        let err = combine_backend_hits(
            BackendState::Failed(anyhow::anyhow!("collection not found")),
            BackendState::Available(vec![hit("lexical")]),
            "q",
            &options(),
            false,
        )
        .unwrap_err();
        assert!(err.to_string().contains("vector backend failed"));
        assert!(err.to_string().contains("collection not found"));
    }

    /// Explicit opt-in returns lexical hits with degraded=true.
    #[test]
    fn vector_failure_degrades_only_when_opted_in() {
        let combined = combine_backend_hits(
            BackendState::Failed(anyhow::anyhow!("collection not found")),
            BackendState::Available(vec![hit("lexical")]),
            "q",
            &options(),
            true,
        )
        .unwrap();
        assert_eq!(combined.hits.len(), 1);
        assert_eq!(combined.hits[0].chunk.content, "lexical");
        assert!(combined.degraded);
        assert!(combined.backend_errors[0].contains("collection not found"));
    }

    /// Negative control: an absent lexical index is a disabled backend and
    /// fails closed unless explicitly degraded.
    #[test]
    fn disabled_lexical_backend_fails_closed_by_default() {
        let err = combine_backend_hits(
            BackendState::Available(vec![hit("vector")]),
            BackendState::Disabled,
            "q",
            &options(),
            false,
        )
        .unwrap_err();
        assert!(err.to_string().contains("lexical backend disabled"));
    }

    #[test]
    fn disabled_lexical_backend_degrades_when_opted_in() {
        let combined = combine_backend_hits(
            BackendState::Available(vec![hit("vector")]),
            BackendState::Disabled,
            "q",
            &options(),
            true,
        )
        .unwrap();
        assert_eq!(combined.hits.len(), 1);
        assert_eq!(combined.hits[0].chunk.content, "vector");
        assert!(combined.degraded);
        assert_eq!(combined.backend_errors, vec!["lexical backend disabled"]);
    }

    /// Negative control: disabled embeddings fail closed by default.
    #[test]
    fn disabled_vector_backend_fails_closed_by_default() {
        let err = combine_backend_hits(
            BackendState::Disabled,
            BackendState::Available(vec![hit("lexical")]),
            "q",
            &options(),
            false,
        )
        .unwrap_err();
        assert!(err.to_string().contains("vector backend disabled"));
    }

    #[test]
    fn disabled_vector_backend_degrades_when_opted_in() {
        let combined = combine_backend_hits(
            BackendState::Disabled,
            BackendState::Available(vec![hit("lexical")]),
            "q",
            &options(),
            true,
        )
        .unwrap();
        assert_eq!(combined.hits.len(), 1);
        assert_eq!(combined.hits[0].chunk.content, "lexical");
        assert!(combined.degraded);
        assert_eq!(combined.backend_errors, vec!["vector backend disabled"]);
    }

    /// No usable backend: a disabled vector backend plus a failed lexical
    /// backend is a structured error even with degraded opt-in.
    #[test]
    fn disabled_vector_and_failed_lexical_is_an_error() {
        let err = combine_backend_hits(
            BackendState::Disabled,
            BackendState::Failed(anyhow::anyhow!("lexical reader locked")),
            "q",
            &options(),
            true,
        )
        .unwrap_err();
        assert!(err.to_string().contains("embeddings are disabled"));
        assert!(err.to_string().contains("lexical reader locked"));
    }

    /// No usable backend: a failed vector backend plus an absent lexical
    /// index is a structured error.
    #[test]
    fn failed_vector_and_disabled_lexical_is_an_error() {
        let err = combine_backend_hits(
            BackendState::Failed(anyhow::anyhow!("collection not found")),
            BackendState::Disabled,
            "q",
            &options(),
            false,
        )
        .unwrap_err();
        assert!(err.to_string().contains("no lexical index exists"));
        assert!(err.to_string().contains("collection not found"));
    }

    /// Both backends failing is one structured error naming both causes.
    #[test]
    fn both_backends_fail_with_structured_error() {
        let err = combine_backend_hits(
            BackendState::Failed(anyhow::anyhow!("vector down")),
            BackendState::Failed(anyhow::anyhow!("lexical down")),
            "q",
            &options(),
            false,
        )
        .unwrap_err();
        assert!(err.to_string().contains("vector and lexical"));
        assert!(err.to_string().contains("vector down"));
        assert!(err.to_string().contains("lexical down"));
    }

    /// Both backends usable still fuses the two hit lists without degradation.
    #[test]
    fn both_backends_available_fuse() {
        let combined = combine_backend_hits(
            BackendState::Available(vec![hit("v")]),
            BackendState::Available(vec![hit("l")]),
            "q",
            &options(),
            false,
        )
        .unwrap();
        assert_eq!(combined.hits.len(), 2);
        assert!(!combined.degraded);
        assert!(combined.backend_errors.is_empty());
    }

    /// A failed lexical backend still applies the extension filter and limit
    /// when degraded output is explicitly allowed.
    #[test]
    fn lexical_failure_filters_and_limits_vector_hits() {
        let (rust, python) = rust_and_python_hits();
        let combined = combine_backend_hits(
            BackendState::Available(vec![python, rust]),
            BackendState::Failed(anyhow::anyhow!("index reader locked")),
            "q",
            &filtered_options(),
            true,
        )
        .unwrap();
        assert_eq!(combined.hits.len(), 1);
        assert_eq!(combined.hits[0].chunk.relative_path, "src/lib.rs");
    }

    /// A disabled lexical backend still applies the extension filter and limit.
    #[test]
    fn disabled_lexical_filters_and_limits_vector_hits() {
        let (rust, python) = rust_and_python_hits();
        let combined = combine_backend_hits(
            BackendState::Available(vec![python, rust]),
            BackendState::Disabled,
            "q",
            &filtered_options(),
            true,
        )
        .unwrap();
        assert_eq!(combined.hits.len(), 1);
        assert_eq!(combined.hits[0].chunk.relative_path, "src/lib.rs");
    }

    /// A failed vector backend still applies the extension filter and limit.
    #[test]
    fn vector_failure_filters_and_limits_lexical_hits() {
        let (rust, python) = rust_and_python_hits();
        let combined = combine_backend_hits(
            BackendState::Failed(anyhow::anyhow!("collection not found")),
            BackendState::Available(vec![python, rust]),
            "q",
            &filtered_options(),
            true,
        )
        .unwrap();
        assert_eq!(combined.hits.len(), 1);
        assert_eq!(combined.hits[0].chunk.relative_path, "src/lib.rs");
    }

    /// A disabled vector backend still applies the extension filter and limit.
    #[test]
    fn disabled_vector_filters_and_limits_lexical_hits() {
        let (rust, python) = rust_and_python_hits();
        let combined = combine_backend_hits(
            BackendState::Disabled,
            BackendState::Available(vec![python, rust]),
            "q",
            &filtered_options(),
            true,
        )
        .unwrap();
        assert_eq!(combined.hits.len(), 1);
        assert_eq!(combined.hits[0].chunk.relative_path, "src/lib.rs");
    }

    /// Unknown flags are usage errors (exit 2).
    #[tokio::test]
    async fn unknown_flag_is_a_usage_error() {
        assert_eq!(run(&args(&["index", "--bogus"])).await.unwrap(), 2);
        assert_eq!(
            run(&args(&["search", "p", "q", "--nope"])).await.unwrap(),
            2
        );
    }

    /// Extra positionals are usage errors (exit 2).
    #[tokio::test]
    async fn extra_positionals_are_usage_errors() {
        assert_eq!(run(&args(&["index", "a", "b"])).await.unwrap(), 2);
        assert_eq!(run(&args(&["status", "a", "b"])).await.unwrap(), 2);
        assert_eq!(run(&args(&["collections", "x"])).await.unwrap(), 2);
        assert_eq!(run(&args(&["search", "a", "b", "c"])).await.unwrap(), 2);
    }

    /// Missing required arguments are usage errors (exit 2).
    #[tokio::test]
    async fn missing_arguments_are_usage_errors() {
        assert_eq!(run(&args(&["index"])).await.unwrap(), 2);
        assert_eq!(run(&args(&["search", "only-path"])).await.unwrap(), 2);
        assert_eq!(run(&args(&["drop"])).await.unwrap(), 2);
    }

    /// `update` rejects a `--force` flag (exit 2).
    #[tokio::test]
    async fn update_rejects_force_flag() {
        assert_eq!(run(&args(&["update", "--force"])).await.unwrap(), 2);
    }

    /// `overview` flag misuse is a usage error (exit 2); a nonexistent path
    /// with valid flags is a runtime error (Err, exit 1).
    #[tokio::test]
    async fn overview_verb_validates_flags() {
        assert_eq!(run(&args(&["overview"])).await.unwrap(), 2);
        assert_eq!(run(&args(&["overview", "--depth"])).await.unwrap(), 2);
        assert_eq!(run(&args(&["overview", "--tokens"])).await.unwrap(), 2);
        assert_eq!(
            run(&args(&["overview", "/definitely/not/here", "--depth", "0"]))
                .await
                .unwrap(),
            2
        );
        assert_eq!(
            run(&args(&["overview", "/definitely/not/here", "--depth", "x"]))
                .await
                .unwrap(),
            2
        );
        assert_eq!(
            run(&args(&["overview", "/definitely/not/here", "--bogus"]))
                .await
                .unwrap(),
            2
        );
        assert_eq!(run(&args(&["overview", "a", "b"])).await.unwrap(), 2);
        assert!(run(&args(&["overview", "/definitely/not/here"]))
            .await
            .is_err());
    }

    /// A query starting with `-` after `--` is kept as the query, not a flag.
    #[tokio::test]
    async fn usage_verb_validates_flags() {
        assert_eq!(run(&args(&["usage", "--bogus"])).await.unwrap(), 2);
        assert_eq!(run(&args(&["usage", "--since"])).await.unwrap(), 2);
        assert_eq!(run(&args(&["usage", "--repo"])).await.unwrap(), 2);
        assert_eq!(run(&args(&["usage", "positional"])).await.unwrap(), 2);
        assert_eq!(
            run(&args(&["usage", "--since", "not-a-spec"]))
                .await
                .unwrap(),
            2
        );
    }

    #[tokio::test]
    // The env guard must stay held for the whole `run` call, which reads
    // SINDEXER_USAGE_LOG while awaiting; a scoped lock would drop protection.
    #[allow(clippy::await_holding_lock)]
    async fn usage_verb_reports_from_configured_log() {
        let lock = crate::usage::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let log_path = dir.path().join("usage.jsonl");
        std::fs::write(
            &log_path,
            concat!(
                r#"{"v":"0.1.0","ts_ms":1000,"ts":"1970-01-01T00:00:01Z","event":"search","mode":"cli","repo":"/r","query":"q","limit":5,"results":1,"excerpt_chars":10,"hit_files":1,"hit_file_bytes":800,"top_hit_file_bytes":800,"output_bytes":200,"duration_ms":5,"error":null}"#,
                "\n"
            ),
        )
        .unwrap();
        std::env::set_var(crate::usage::USAGE_LOG_ENV, log_path.to_str().unwrap());

        let code = run(&args(&["usage"])).await.unwrap();
        std::env::remove_var(crate::usage::USAGE_LOG_ENV);
        drop(lock);
        assert_eq!(code, 0);
    }

    #[tokio::test]
    async fn query_starting_with_dash_after_separator_is_kept() {
        // Path does not exist, so this is a runtime error (exit via Err),
        // proving the query was not parsed as a flag.
        assert!(
            run(&args(&["search", "/definitely/not/here", "--", "--limit"]))
                .await
                .is_err()
        );
    }

    fn completed_status() -> crate::types::IndexStatus {
        crate::types::IndexStatus {
            total_files: 12,
            processed_files: 12,
            total_chunks: 48,
            embeddings_generated: 48,
            vectors_inserted: 48,
            status: crate::types::IndexState::Completed,
        }
    }

    #[test]
    fn status_response_json_marks_present_collection() {
        let status = completed_status();
        let payload =
            super::status_response_json(&status, "code_chunks_test", Some(true), &[]).unwrap();
        assert_eq!(payload["status"], "completed");
        assert_eq!(payload["collection_exists"], true);
        assert!(payload.get("collection").is_none());
        assert_eq!(payload["vectors_inserted"], 48);
        assert_eq!(payload["probe_errors"], serde_json::json!([]));
    }

    #[test]
    fn status_response_json_overrides_completed_when_collection_missing() {
        let status = completed_status();
        let payload =
            super::status_response_json(&status, "code_chunks_test", Some(false), &[]).unwrap();
        assert_eq!(payload["status"], "missing_collection");
        assert_eq!(payload["collection_exists"], false);
        assert_eq!(payload["collection"], "code_chunks_test");
        assert_eq!(payload["vectors_inserted"], 48);
    }

    #[test]
    fn status_response_json_preserves_non_completed_when_collection_missing() {
        let status = crate::types::IndexStatus {
            status: crate::types::IndexState::Idle,
            ..crate::types::IndexStatus::default()
        };
        let payload =
            super::status_response_json(&status, "code_chunks_test", Some(false), &[]).unwrap();
        assert_eq!(payload["status"], "idle");
        assert_eq!(payload["collection_exists"], false);
        assert!(payload.get("collection").is_none());
    }

    #[test]
    fn status_response_json_preserves_status_when_probe_errors() {
        let status = completed_status();
        let payload = super::status_response_json(
            &status,
            "code_chunks_test",
            None,
            &["has_collection failed for code_chunks_test: backend down".to_string()],
        )
        .unwrap();
        assert_eq!(payload["status"], "completed");
        assert!(payload.get("collection_exists").is_none());
        assert!(payload.get("collection").is_none());
        assert_eq!(
            payload["probe_errors"],
            serde_json::json!(["has_collection failed for code_chunks_test: backend down"])
        );
    }

    async fn spawn_one_shot_milvus_has_server(
        has_collection: bool,
    ) -> (String, tokio::task::JoinHandle<()>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let body = serde_json::json!({
            "code": 0,
            "data": { "has": has_collection }
        })
        .to_string();
        let handle = tokio::spawn(async move {
            if let Ok((mut socket, _)) = listener.accept().await {
                let mut buf = [0u8; 2048];
                let _ = socket.read(&mut buf).await;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = socket.write_all(resp.as_bytes()).await;
            }
        });
        (format!("http://{addr}"), handle)
    }

    #[tokio::test]
    async fn resolve_status_json_detects_missing_collection_without_mutating_disk() {
        let (base_url, handle) = spawn_one_shot_milvus_has_server(false).await;
        let repo_dir = tempfile::tempdir().unwrap();
        let config = crate::config::Config {
            milvus_url: base_url.clone(),
            ..crate::config::Config::default()
        };
        let state = crate::mcp::state::create_shared_state_with_components(
            config,
            crate::embedding::Embedder::Disabled,
            crate::vectordb::VectorStore::Milvus(crate::vectordb::MilvusClient::new(
                &base_url, None,
            )),
        );
        let completed = completed_status();
        state
            .manifest_store
            .write_status(repo_dir.path(), &completed)
            .unwrap();

        let payload = super::resolve_status_json(&state, repo_dir.path())
            .await
            .unwrap();
        let _ = handle.await;

        assert_eq!(payload["status"], "missing_collection");
        assert_eq!(payload["collection_exists"], false);
        assert_eq!(payload["probe_errors"], serde_json::json!([]));
        assert_eq!(
            payload["collection"],
            crate::vectordb::collection_name_from_path(repo_dir.path())
        );

        let disk_status = state
            .manifest_store
            .load_status(repo_dir.path())
            .unwrap()
            .unwrap();
        assert_eq!(disk_status.status, crate::types::IndexState::Completed);
        assert_eq!(disk_status.vectors_inserted, 48);
    }

    #[tokio::test]
    async fn resolve_status_json_handles_present_collection_and_unreachable_probe() {
        let (base_url, handle) = spawn_one_shot_milvus_has_server(true).await;
        let repo_dir = tempfile::tempdir().unwrap();
        let config = crate::config::Config {
            milvus_url: base_url.clone(),
            ..crate::config::Config::default()
        };
        let state = crate::mcp::state::create_shared_state_with_components(
            config,
            crate::embedding::Embedder::Disabled,
            crate::vectordb::VectorStore::Milvus(crate::vectordb::MilvusClient::new(
                &base_url, None,
            )),
        );
        state
            .manifest_store
            .write_status(repo_dir.path(), &completed_status())
            .unwrap();

        let present_payload = super::resolve_status_json(&state, repo_dir.path())
            .await
            .unwrap();
        let _ = handle.await;
        assert_eq!(present_payload["status"], "completed");
        assert_eq!(present_payload["collection_exists"], true);
        assert!(present_payload.get("collection").is_none());
        assert_eq!(present_payload["probe_errors"], serde_json::json!([]));

        // Bind then drop a listener so the port refuses connections (probe error -> None).
        let dead_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let dead_url = format!("http://{}", dead_listener.local_addr().unwrap());
        drop(dead_listener);
        let offline_state = crate::mcp::state::create_shared_state_with_components(
            crate::config::Config {
                milvus_url: dead_url.clone(),
                ..crate::config::Config::default()
            },
            crate::embedding::Embedder::Disabled,
            crate::vectordb::VectorStore::Milvus(crate::vectordb::MilvusClient::new(
                &dead_url, None,
            )),
        );
        let offline_payload = super::resolve_status_json(&offline_state, repo_dir.path())
            .await
            .unwrap();
        assert_eq!(offline_payload["status"], "completed");
        assert!(offline_payload.get("collection_exists").is_none());
        assert!(offline_payload.get("collection").is_none());
        let probe_errors = offline_payload["probe_errors"].as_array().unwrap();
        assert_eq!(probe_errors.len(), 1);
        assert!(probe_errors[0]
            .as_str()
            .unwrap()
            .contains("has_collection failed"));
    }

    #[tokio::test]
    async fn resolve_status_json_records_live_rows_probe_error() {
        let dead_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let dead_url = format!("http://{}", dead_listener.local_addr().unwrap());
        drop(dead_listener);
        let repo_dir = tempfile::tempdir().unwrap();
        let state = crate::mcp::state::create_shared_state_with_components(
            crate::config::Config {
                milvus_url: dead_url.clone(),
                ..crate::config::Config::default()
            },
            crate::embedding::Embedder::Disabled,
            crate::vectordb::VectorStore::Milvus(crate::vectordb::MilvusClient::new(
                &dead_url, None,
            )),
        );

        let payload = super::resolve_status_json(&state, repo_dir.path())
            .await
            .unwrap();
        let probe_errors = payload["probe_errors"].as_array().unwrap();
        assert_eq!(probe_errors.len(), 2);
        assert!(probe_errors
            .iter()
            .any(|error| error.as_str().unwrap().contains("collection_stats failed")));
        assert!(probe_errors
            .iter()
            .any(|error| error.as_str().unwrap().contains("has_collection failed")));
    }

    #[tokio::test]
    async fn fleet_search_flags_validate_positionals() {
        assert_eq!(run(&args(&["search", "--fleet"])).await.unwrap(), 2);
        assert_eq!(
            run(&args(&["search", "--fleet", "a", "b"])).await.unwrap(),
            2
        );
        assert_eq!(
            run(&args(&["search", "--targets-file", "t.json", "a", "b"]))
                .await
                .unwrap(),
            2
        );
        assert_eq!(
            run(&args(&["search", "--include-root", "/tmp", "a", "b"]))
                .await
                .unwrap(),
            2
        );
        assert_eq!(
            run(&args(&["search", "--fleet", "--targets-file"]))
                .await
                .unwrap(),
            2
        );
    }
}
