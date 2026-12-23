//! MCP tool definitions for codebase indexing and semantic search.

use std::future::Future;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rmcp::{
    handler::server::{
        tool::{ToolCallContext, ToolRouter},
        wrapper::Parameters,
    },
    model::{
        CallToolRequestParams, CallToolResult, ListToolsResult, PaginatedRequestParams,
        ServerCapabilities, ServerInfo,
    },
    service::{RequestContext, RoleServer},
    tool, tool_router, ErrorData as McpError, Json, ServerHandler,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use tokio::task;
use tokio::time::{sleep, Duration};
use tracing::{debug, info};

use super::hybrid::{HybridFusionOptions, HybridHit};
use super::indexer::{
    self, can_apply_live_rows, checked_live_row_count, should_request_live_rows, IndexerState,
};
use super::state::{create_default_shared_state, SharedState};
use crate::cli::{combine_backend_hits, BackendState};
use crate::lexical::LexicalIndex;
use crate::types::{IndexState, IndexStatus};
use crate::vectordb::collection_name_from_path;

// ============================================================================
// Tool Input Schemas
// ============================================================================

/// Parameters for indexing a codebase.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct IndexCodebaseParams {
    /// Absolute path to the codebase directory to index.
    pub path: String,
    /// Force re-indexing even if an index already exists.
    #[serde(default)]
    pub force: bool,
}

/// Parameters for updating a codebase index, with scoped self-healing.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct UpdateIndexParams {
    /// Absolute path to the codebase directory to update.
    pub path: String,
}

/// Parameters for searching indexed code.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct SearchCodeParams {
    /// Absolute path to the indexed codebase.
    pub path: String,
    /// Natural language or code query to search for.
    pub query: String,
    /// Maximum number of results to return.
    #[serde(default = "default_limit")]
    pub limit: u32,
    /// Optional file extensions to include in the results (e.g. ["rs", "py"]).
    #[serde(default)]
    pub extensions: Vec<String>,
    /// Return surviving hits with degraded=true instead of failing when a
    /// backend is missing or failed.
    #[serde(default)]
    pub allow_degraded: bool,
}

fn default_limit() -> u32 {
    10
}

/// Counts bytes written without buffering them, so the MCP telemetry wrapper
/// can measure the serialized payload size without building the full string.
struct Counter(usize);

impl Write for Counter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0 += buf.len();
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Best-effort usage event for an MCP index/update tool call, mirroring the
/// CLI verbs' telemetry so both modes land in the same log.
fn log_mcp_index_usage(
    verb: &str,
    path: &Path,
    started: std::time::Instant,
    result: &anyhow::Result<indexer::IndexResult>,
) {
    crate::usage::log_index(crate::usage::IndexLog {
        mode: "mcp",
        verb,
        repo: path,
        files_processed: result.as_ref().ok().map(|r| r.files_processed),
        chunks_created: result.as_ref().ok().map(|r| r.chunks_created),
        duration_ms: started.elapsed().as_millis() as u64,
        lexical_only: result.as_ref().map(|r| r.lexical_only).unwrap_or(false),
        error: result.as_ref().err().map(|err| err.to_string()).as_deref(),
        partial: result
            .as_ref()
            .err()
            .and_then(|err| err.downcast_ref::<indexer::IndexRunError>())
            .map(|run_error| run_error.progress),
    });
}

fn mirror_index_status(
    shared_state: SharedState,
    indexer_state: Arc<IndexerState>,
    path: PathBuf,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        loop {
            let status = indexer_state.get_status().await;
            if is_default_idle_status(&status) {
                sleep(Duration::from_millis(25)).await;
                continue;
            }
            let done = !matches!(status.status, crate::types::IndexState::Indexing);
            shared_state.set_status(path.clone(), status);
            if done {
                break;
            }
            sleep(Duration::from_millis(250)).await;
        }
    })
}

fn is_default_idle_status(status: &IndexStatus) -> bool {
    status.status == crate::types::IndexState::Idle
        && status.total_files == 0
        && status.processed_files == 0
        && status.total_chunks == 0
        && status.embeddings_generated == 0
        && status.vectors_inserted == 0
}

/// Parameters for checking indexing status.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct GetIndexingStatusParams {
    /// Absolute path to the codebase to check.
    pub path: String,
}

/// Parameters for clearing an index.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ClearIndexParams {
    /// Absolute path to the codebase whose index should be cleared.
    pub path: String,
}

/// Parameters for listing collections (no params needed).
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ListCollectionsParams {}

/// Parameters for getting collection statistics.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct CollectionStatsParams {
    /// Exact collection name in Milvus/Zilliz.
    pub collection_name: String,
}

/// Parameters for dropping a collection by name.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct DropCollectionParams {
    /// Exact collection name to drop.
    pub collection_name: String,
}

// ============================================================================
// Tool Output Schemas
// ============================================================================

/// Result of an indexing operation.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct IndexResult {
    /// Whether the indexing operation succeeded.
    pub success: bool,
    /// Human-readable message describing the result.
    pub message: String,
    /// Path that was indexed.
    pub path: PathBuf,
    /// Number of files indexed.
    pub files_indexed: usize,
    /// Number of code chunks created.
    pub chunks_created: usize,
}

/// A single search result from semantic code search.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct SearchResultItem {
    /// Path to the file containing the match.
    pub file_path: PathBuf,
    /// Path relative to the repository root.
    pub relative_path: String,
    /// The matching code snippet.
    pub content: String,
    /// Starting line number (1-indexed).
    pub start_line: u32,
    /// Ending line number (1-indexed, inclusive).
    pub end_line: u32,
    /// Programming language of the code.
    pub language: String,
    /// Similarity score (0.0 to 1.0, higher is more relevant).
    pub score: f32,
}

/// Result of a search operation.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct SearchResults {
    /// The search results.
    pub results: Vec<SearchResultItem>,
    /// Number of results returned.
    pub count: usize,
    /// True when a backend was missing or failed and surviving hits were
    /// returned because `allow_degraded` was set.
    pub degraded: bool,
    /// Every failed or disabled backend recorded during the search.
    pub backend_errors: Vec<String>,
}

/// Result of clearing an index.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ClearResult {
    /// Whether the clear operation succeeded.
    pub success: bool,
    /// Human-readable message describing the result.
    pub message: String,
    /// Path whose index was cleared.
    pub path: PathBuf,
}

/// Info about a single collection.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct CollectionInfo {
    /// Collection name in the vector database.
    pub name: String,
    /// Number of vectors/rows in the collection.
    pub row_count: u64,
}

/// Result of listing collections.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ListCollectionsResult {
    /// All collections in the vector database.
    pub collections: Vec<CollectionInfo>,
    /// Total number of collections.
    pub count: usize,
}

/// Result of getting collection statistics.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct CollectionStatsResult {
    /// Collection name.
    pub collection_name: String,
    /// Number of vectors/rows.
    pub row_count: u64,
}

/// Result of dropping a collection.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct DropCollectionResult {
    /// Whether the drop succeeded.
    pub success: bool,
    /// Human-readable message.
    pub message: String,
    /// Collection that was dropped.
    pub collection_name: String,
}

// ============================================================================
// Tool Handler
// ============================================================================

/// MCP tool handler for codebase indexing and semantic search.
#[derive(Clone)]
pub struct CodebaseTools {
    state: SharedState,
    tool_router: ToolRouter<Self>,
}

impl CodebaseTools {
    /// Create a new tool handler instance.
    pub fn new() -> Self {
        Self::with_state(create_default_shared_state())
    }

    /// Create a new tool handler instance with shared state.
    pub fn with_state(state: SharedState) -> Self {
        Self {
            state,
            tool_router: Self::tool_router(),
        }
    }

    /// Create from an existing Sindexer instance, sharing its state.
    pub fn from_sindexer(sindexer: &crate::api::Sindexer) -> Self {
        Self::with_state(sindexer.shared_state().clone())
    }

    /// Get the tool router for this handler.
    pub fn router(&self) -> &ToolRouter<Self> {
        &self.tool_router
    }
}

impl Default for CodebaseTools {
    fn default() -> Self {
        Self::new()
    }
}

fn invalid_path(message: impl Into<String>) -> McpError {
    McpError::invalid_params(message.into(), None)
}

fn validate_directory_path(path: &str) -> Result<PathBuf, McpError> {
    let path = PathBuf::from(path);

    if !path.is_absolute() {
        return Err(invalid_path(format!(
            "Path must be absolute: {}",
            path.display()
        )));
    }

    if !path.exists() {
        return Err(invalid_path(format!(
            "Path does not exist: {}",
            path.display()
        )));
    }

    if !path.is_dir() {
        return Err(invalid_path(format!(
            "Path is not a directory: {}",
            path.display()
        )));
    }

    Ok(path)
}

fn validate_absolute_path(path: &str) -> Result<PathBuf, McpError> {
    let path = PathBuf::from(path);

    if !path.is_absolute() {
        return Err(invalid_path(format!(
            "Path must be absolute: {}",
            path.display()
        )));
    }

    Ok(path)
}

impl ServerHandler for CodebaseTools {
    fn get_info(&self) -> ServerInfo {
        ServerInfo::new(ServerCapabilities::builder().enable_tools().build())
            .with_instructions("Semantic code indexing and search MCP server")
    }

    fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> impl Future<Output = Result<ListToolsResult, McpError>> + Send + '_ {
        std::future::ready(Ok(ListToolsResult {
            tools: self.tool_router.list_all(),
            ..Default::default()
        }))
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        context: RequestContext<RoleServer>,
    ) -> Result<CallToolResult, McpError> {
        let tool_context = ToolCallContext::new(self, request, context);
        self.tool_router.call(tool_context).await
    }
}

#[tool_router]
impl CodebaseTools {
    /// Index a codebase for semantic search.
    ///
    /// Walks the directory tree, extracts code chunks using tree-sitter,
    /// generates embeddings, and stores them in a vector database.
    #[tool(
        name = "index_codebase",
        description = "Index a codebase directory for semantic code search. Walks the directory, \
                       parses source files, extracts code chunks, and generates embeddings. \
                       This may perform an initial full build when no compatible index exists. \
                       Use force=true only when a full rebuild is intended."
    )]
    async fn index_codebase(
        &self,
        params: Parameters<IndexCodebaseParams>,
    ) -> Result<Json<IndexResult>, McpError> {
        let params = params.0;
        info!(path = %params.path, force = params.force, "index_codebase called");
        let path = validate_directory_path(&params.path)?;
        crate::exclusions::check_access(&path, "index")
            .map_err(|err| McpError::invalid_params(err.to_string(), None))?;

        if self.state.is_indexing(&path) && !params.force {
            return Err(invalid_path(format!(
                "Indexing is already running for {}. Use force=true to rebuild the index.",
                path.display()
            )));
        }

        let indexer_state = indexer::create_indexer_state(&self.state, &path);
        self.state.indexing_status.insert(
            path.clone(),
            IndexStatus {
                total_files: 0,
                processed_files: 0,
                total_chunks: 0,
                embeddings_generated: 0,
                vectors_inserted: 0,
                status: crate::types::IndexState::Indexing,
            },
        );
        let status_mirror =
            mirror_index_status(self.state.clone(), indexer_state.clone(), path.clone());
        let started = std::time::Instant::now();
        let result = indexer::index_codebase(&indexer_state, &path, params.force).await;
        let _ = status_mirror.await;
        log_mcp_index_usage("index", &path, started, &result);
        let result = result.map_err(|err| McpError::internal_error(err.to_string(), None))?;

        let mode_hint = if result.lexical_only {
            " (lexical only; set EMBEDDING_URL for semantic search)"
        } else {
            ""
        };
        info!(
            path = %params.path,
            files_indexed = result.files_processed,
            chunks_created = result.chunks_created,
            "index_codebase completed"
        );
        Ok(Json(IndexResult {
            success: true,
            message: if result.warnings.is_empty() {
                format!("Indexed {}{}", params.path, mode_hint)
            } else {
                format!(
                    "Indexed {} ({}){}",
                    params.path,
                    result.warnings.join("; "),
                    mode_hint
                )
            },
            path,
            files_indexed: result.files_processed,
            chunks_created: result.chunks_created,
        }))
    }

    /// Update a codebase index, rebuilding only its scope when needed.
    #[tool(
        name = "update_index",
        description = "Update a codebase index. Changed and deleted files are handled incrementally; a \
                       missing or incompatible scoped manifest or collection is rebuilt safely for \
                       that codebase."
    )]
    async fn update_index(
        &self,
        params: Parameters<UpdateIndexParams>,
    ) -> Result<Json<IndexResult>, McpError> {
        let params = params.0;
        info!(path = %params.path, "update_index called");
        let path = validate_directory_path(&params.path)?;
        crate::exclusions::check_access(&path, "update")
            .map_err(|err| McpError::invalid_params(err.to_string(), None))?;

        if self.state.is_indexing(&path) {
            return Err(invalid_path(format!(
                "Indexing is already running for {}. Wait for it to complete before updating.",
                path.display()
            )));
        }

        let indexer_state = indexer::create_indexer_state(&self.state, &path);
        self.state.indexing_status.insert(
            path.clone(),
            IndexStatus {
                total_files: 0,
                processed_files: 0,
                total_chunks: 0,
                embeddings_generated: 0,
                vectors_inserted: 0,
                status: crate::types::IndexState::Indexing,
            },
        );
        let status_mirror =
            mirror_index_status(self.state.clone(), indexer_state.clone(), path.clone());
        let started = std::time::Instant::now();
        let result = indexer::update_codebase_index(&indexer_state, &path).await;
        let _ = status_mirror.await;
        log_mcp_index_usage("update", &path, started, &result);
        let result = result.map_err(|err| McpError::internal_error(err.to_string(), None))?;

        let mode_hint = if result.lexical_only {
            " (lexical only; set EMBEDDING_URL for semantic search)"
        } else {
            ""
        };
        info!(
            path = %params.path,
            files_indexed = result.files_processed,
            chunks_created = result.chunks_created,
            "update_index completed"
        );
        Ok(Json(IndexResult {
            success: true,
            message: if result.warnings.is_empty() {
                format!("Updated {}{}", params.path, mode_hint)
            } else {
                format!(
                    "Updated {} ({}){}",
                    params.path,
                    result.warnings.join("; "),
                    mode_hint
                )
            },
            path,
            files_indexed: result.files_processed,
            chunks_created: result.chunks_created,
        }))
    }

    /// Search indexed code using semantic similarity.
    ///
    /// Converts the query to an embedding and finds the most similar
    /// code chunks in the vector database.
    #[tool(
        name = "search_code",
        description = "Search indexed code using natural language or code queries. \
                       Returns the most semantically similar code chunks from the indexed codebase."
    )]
    async fn search_code(
        &self,
        params: Parameters<SearchCodeParams>,
    ) -> Result<Json<SearchResults>, McpError> {
        let params = params.0;
        info!(path = %params.path, query = %params.query, limit = params.limit, "search_code called");
        let started = std::time::Instant::now();
        let outcome = self.run_search_code(&params).await;
        let duration_ms = started.elapsed().as_millis() as u64;
        match outcome {
            Ok((results, path, metrics)) => {
                let mut counter = Counter(0);
                let output_bytes = serde_json::to_writer(&mut counter, &results)
                    .map(|_| counter.0)
                    .unwrap_or(0);
                crate::usage::log_search(crate::usage::SearchLog {
                    mode: "mcp",
                    repo: &path,
                    query: &params.query,
                    limit: params.limit as usize,
                    duration_ms,
                    metrics,
                    output_bytes,
                    error: None,
                    fleet: None,
                });
                info!(result_count = results.count, "search_code completed");
                Ok(Json(results))
            }
            Err(err) => {
                let message = err.to_string();
                crate::usage::log_search(crate::usage::SearchLog {
                    mode: "mcp",
                    repo: Path::new(&params.path),
                    query: &params.query,
                    limit: params.limit as usize,
                    duration_ms,
                    metrics: crate::usage::HitMetrics::default(),
                    output_bytes: 0,
                    error: Some(&message),
                    fleet: None,
                });
                Err(err)
            }
        }
    }

    /// Search core shared with the telemetry wrapper above: returns the
    /// results plus the validated path and hit measurements for the log.
    async fn run_search_code(
        &self,
        params: &SearchCodeParams,
    ) -> Result<(SearchResults, PathBuf, crate::usage::HitMetrics), McpError> {
        let path = validate_directory_path(&params.path)?;
        crate::exclusions::check_access(&path, "search")
            .map_err(|err| McpError::invalid_params(err.to_string(), None))?;

        // Validate limit
        if params.limit == 0 {
            return Err(McpError::invalid_params(
                "Limit must be greater than 0".to_string(),
                None,
            ));
        }

        let collection = collection_name_from_path(&path);
        let vector_hits = if self.state.embedder.is_enabled() {
            match self
                .state
                .search(&collection, &params.query, params.limit as usize)
                .await
            {
                Ok(results) => BackendState::Available(
                    results
                        .into_iter()
                        .map(|result| HybridHit {
                            chunk: result.chunk,
                            score: result.score,
                        })
                        .collect(),
                ),
                Err(err) => BackendState::Failed(err),
            }
        } else {
            BackendState::Disabled
        };
        let lexical_path = path.clone();
        let lexical_query = params.query.clone();
        let lexical_limit = params.limit as usize;
        let lexical_hits =
            match task::spawn_blocking(move || -> anyhow::Result<Option<Vec<HybridHit>>> {
                if !LexicalIndex::exists(&lexical_path)? {
                    return Ok(None);
                }

                let lexical_index = LexicalIndex::open(&lexical_path)?;
                let mut hits = lexical_index.search(&lexical_query, lexical_limit)?;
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
                Err(err) => BackendState::Failed(anyhow::anyhow!(
                    "failed to join lexical search task: {err}"
                )),
            };
        let options = HybridFusionOptions {
            limit: params.limit as usize,
            extension_filter: params.extensions.clone(),
        };
        let combined = combine_backend_hits(
            vector_hits,
            lexical_hits,
            &params.query,
            &options,
            params.allow_degraded,
        )
        .map_err(|err| McpError::internal_error(err.to_string(), None))?;
        let metrics = crate::usage::measure_hits(&path, &combined.hits);

        let results = combined
            .hits
            .into_iter()
            .map(|result| SearchResultItem {
                file_path: result.chunk.file_path,
                relative_path: result.chunk.relative_path,
                content: result.chunk.content,
                start_line: result.chunk.start_line,
                end_line: result.chunk.end_line,
                language: result.chunk.language,
                score: result.score,
            })
            .collect::<Vec<_>>();

        Ok((
            SearchResults {
                count: results.len(),
                results,
                degraded: combined.degraded,
                backend_errors: combined.backend_errors,
            },
            path,
            metrics,
        ))
    }

    /// Get the current indexing status for a codebase.
    #[tool(
        name = "get_indexing_status",
        description = "Check the indexing status of a codebase. Returns information about \
                       whether indexing is in progress, completed, or not started."
    )]
    async fn get_indexing_status(
        &self,
        params: Parameters<GetIndexingStatusParams>,
    ) -> Result<Json<IndexStatus>, McpError> {
        let params = params.0;
        debug!(path = %params.path, "get_indexing_status called");
        let path = validate_absolute_path(&params.path)?;

        // Validate path
        if !path.exists() {
            return Err(McpError::invalid_params(
                format!("Path does not exist: {}", params.path),
                None,
            ));
        }

        let mut status = self.state.get_status(&path);
        {
            let request_live_rows = should_request_live_rows(&status);
            let claims_persisted_vectors =
                status.status == IndexState::Completed && status.vectors_inserted > 0;
            if !request_live_rows && !claims_persisted_vectors {
                return Ok(Json(status));
            }

            let requested_from_idle = status.status == IndexState::Idle;
            let collection = collection_name_from_path(&path);
            let exists = self
                .state
                .vector_store
                .has_collection(&collection)
                .await
                .map_err(|err| {
                    McpError::internal_error(
                        format!(
                            "failed to check collection {collection} for live row count: {err}"
                        ),
                        None,
                    )
                })?;
            if !exists {
                let mut status = self.state.get_status(&path);
                let claims_persisted_vectors =
                    status.status == IndexState::Completed && status.vectors_inserted > 0;
                if claims_persisted_vectors {
                    status = IndexStatus::default();
                }
                return Ok(Json(status));
            }
            if should_request_live_rows(&status) {
                let stats = self
                    .state
                    .vector_store
                    .collection_stats(&collection)
                    .await
                    .map_err(|err| {
                        McpError::internal_error(
                            format!(
                                "failed to read live row count for collection {collection}: {err}"
                            ),
                            None,
                        )
                    })?;
                let live_rows = checked_live_row_count(stats.row_count);
                status = self.state.get_status(&path);
                if live_rows > 0
                    && can_apply_live_rows(&status, requested_from_idle)
                    && (status.vectors_inserted < live_rows
                        || status.embeddings_generated < live_rows
                        || status.total_chunks < live_rows
                        || status.status == IndexState::Idle)
                {
                    status.vectors_inserted = status.vectors_inserted.max(live_rows);
                    status.embeddings_generated = status.embeddings_generated.max(live_rows);
                    status.total_chunks = status.total_chunks.max(live_rows);
                    status.status = IndexState::Completed;
                    self.state.set_status(path.clone(), status.clone());
                }
            }
        }
        Ok(Json(status))
    }

    /// Clear the index for a codebase.
    #[tool(
        name = "clear_index",
        description = "Remove the index for a codebase, freeing up storage. \
                       The codebase will need to be re-indexed before searching."
    )]
    async fn clear_index(
        &self,
        params: Parameters<ClearIndexParams>,
    ) -> Result<Json<ClearResult>, McpError> {
        let params = params.0;
        info!(path = %params.path, "clear_index called");
        let path = validate_absolute_path(&params.path)?;

        let collection_name = collection_name_from_path(&path);
        let had_collection = self
            .state
            .vector_store
            .has_collection(&collection_name)
            .await
            .map_err(|err| McpError::internal_error(err.to_string(), None))?;
        if had_collection {
            self.state
                .vector_store
                .drop_collection(&collection_name)
                .await
                .map_err(|err| McpError::internal_error(err.to_string(), None))?;
        }
        self.state.set_status(path.clone(), IndexStatus::default());
        let _ = self.state.manifest_store.clear_status(&path);

        // Clearing is best-effort here: remove tracked status and report success
        // without failing if the backing collection has not been created yet.
        self.state.indexing_status.remove(&path);
        let lexical_path = path.clone();
        task::spawn_blocking(move || -> anyhow::Result<()> {
            let lexical_index = LexicalIndex::create(&lexical_path)?;
            lexical_index.clear()?;
            Ok(())
        })
        .await
        .map_err(|err| {
            McpError::internal_error(format!("Failed to join lexical clear task: {err}"), None)
        })?
        .map_err(|err| {
            McpError::internal_error(format!("Failed to clear lexical index: {err}"), None)
        })?;
        Ok(Json(ClearResult {
            success: true,
            message: if had_collection {
                format!("Cleared index for {}", path.display())
            } else {
                format!(
                    "No index existed for {}; status reset to idle",
                    path.display()
                )
            },
            path,
        }))
    }

    /// List all collections in the vector database.
    #[tool(
        name = "list_collections",
        description = "List all collections in the vector database with row counts. \
                       Use this to see what codebases are indexed and how large each index is."
    )]
    async fn list_collections(
        &self,
        _params: Parameters<ListCollectionsParams>,
    ) -> Result<Json<ListCollectionsResult>, McpError> {
        debug!("list_collections called");
        let names = self
            .state
            .vector_store
            .list_collections()
            .await
            .map_err(|err| McpError::internal_error(err.to_string(), None))?;

        let mut collections = Vec::with_capacity(names.len());
        for name in &names {
            let row_count = self
                .state
                .vector_store
                .collection_stats(name)
                .await
                .map_err(|err| {
                    McpError::internal_error(
                        format!("failed to read stats for collection {name}: {err}"),
                        None,
                    )
                })?
                .row_count;
            collections.push(CollectionInfo {
                name: name.clone(),
                row_count,
            });
        }

        let count = collections.len();
        Ok(Json(ListCollectionsResult { collections, count }))
    }

    /// Get statistics for a specific collection.
    #[tool(
        name = "collection_stats",
        description = "Get statistics (row count) for a specific collection in the vector database."
    )]
    async fn collection_stats(
        &self,
        params: Parameters<CollectionStatsParams>,
    ) -> Result<Json<CollectionStatsResult>, McpError> {
        let params = params.0;
        debug!(collection = %params.collection_name, "collection_stats called");
        let stats = self
            .state
            .vector_store
            .collection_stats(&params.collection_name)
            .await
            .map_err(|err| McpError::internal_error(err.to_string(), None))?;

        Ok(Json(CollectionStatsResult {
            collection_name: params.collection_name,
            row_count: stats.row_count,
        }))
    }

    /// Drop a collection by name.
    #[tool(
        name = "drop_collection",
        description = "Drop a specific collection from the vector database by name. \
                       This permanently deletes all vectors in the collection. \
                       Use list_collections first to see available collections."
    )]
    async fn drop_collection(
        &self,
        params: Parameters<DropCollectionParams>,
    ) -> Result<Json<DropCollectionResult>, McpError> {
        let params = params.0;
        info!(collection = %params.collection_name, "drop_collection called");
        let exists = self
            .state
            .vector_store
            .has_collection(&params.collection_name)
            .await
            .map_err(|err| McpError::internal_error(err.to_string(), None))?;

        if !exists {
            return Ok(Json(DropCollectionResult {
                success: false,
                message: format!("Collection '{}' does not exist", params.collection_name),
                collection_name: params.collection_name,
            }));
        }

        self.state
            .vector_store
            .drop_collection(&params.collection_name)
            .await
            .map_err(|err| McpError::internal_error(err.to_string(), None))?;

        Ok(Json(DropCollectionResult {
            success: true,
            message: format!("Dropped collection '{}'", params.collection_name),
            collection_name: params.collection_name,
        }))
    }
}

#[cfg(test)]
mod tests {

    /// How long a mock HTTP server waits for its next connection before exiting.
    ///
    /// Generous enough to survive scheduler pressure when the full test suite runs
    /// in parallel; tests that need prompt teardown await the server explicitly.
    const MOCK_SERVER_IDLE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);
    use super::*;
    use std::collections::HashMap;
    use std::io;
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::sync::Mutex;

    use tempfile::tempdir;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    use crate::config::Config;
    use crate::embedding::{
        EmbeddingClient as TestEmbeddingClient, EmbeddingConfig as TestEmbeddingConfig,
    };
    use crate::lexical::test_support::set_test_cache_dir_async;
    use crate::mcp::state::create_shared_state_with_components;
    use crate::splitter::{CodeSplitter, Config as SplitterConfig};
    use crate::walker::CodeWalker;
    use serde_json::json;

    struct MockHttpServer {
        base_url: String,
        handle: tokio::task::JoinHandle<()>,
    }

    impl MockHttpServer {
        /// Stop the mock server.
        ///
        /// The accept loop is aborted instead of awaited: it is only a socket
        /// with canned responses, and awaiting it would block for the whole
        /// idle timeout. The timeout itself is the safety net for tests that
        /// never reach this method, which is what previously made unrelated
        /// tests fail under full parallel load with "failed to prepare vector
        /// collection".
        async fn wait(self) {
            self.handle.abort();
            let _ = self.handle.await;
        }
    }

    async fn spawn_mock_milvus_server(response_body: serde_json::Value) -> MockHttpServer {
        spawn_mock_json_server("/v2/vectordb/entities/search", response_body).await
    }

    async fn spawn_mock_embedding_server(response_body: serde_json::Value) -> MockHttpServer {
        spawn_mock_json_server("/v1/embeddings", response_body).await
    }

    async fn spawn_mock_json_server(
        expected_path: &'static str,
        response_body: serde_json::Value,
    ) -> MockHttpServer {
        spawn_mock_json_server_map_with_limit(HashMap::from([(expected_path, response_body)]), 1)
            .await
    }

    async fn spawn_mock_json_server_map_with_limit(
        responses: HashMap<&'static str, serde_json::Value>,
        max_requests: usize,
    ) -> MockHttpServer {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let mut served_requests = 0usize;
            loop {
                let accept =
                    tokio::time::timeout(MOCK_SERVER_IDLE_TIMEOUT, listener.accept()).await;
                let Ok(Ok((mut stream, _))) = accept else {
                    break;
                };

                let request = read_http_request(&mut stream).await.unwrap();
                let matched = request
                    .lines()
                    .next()
                    .and_then(|line| responses.iter().find(|(path, _)| line.contains(*path)));
                let (status, response_body) = if let Some((_, body)) = matched {
                    ("200 OK", body.to_string())
                } else {
                    (
                        "404 Not Found",
                        r#"{"code":404,"message":"not found"}"#.to_string(),
                    )
                };
                let response = format!(
                    "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                    response_body.len(),
                    response_body
                );
                stream.write_all(response.as_bytes()).await.unwrap();
                served_requests += 1;
                if served_requests >= max_requests {
                    break;
                }
            }
        });

        MockHttpServer {
            base_url: format!("http://{addr}"),
            handle,
        }
    }

    async fn spawn_stateful_milvus_status_server() -> MockHttpServer {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let has_collection = Arc::new(Mutex::new(false));

        let handle = tokio::spawn(async move {
            loop {
                let accept =
                    tokio::time::timeout(MOCK_SERVER_IDLE_TIMEOUT, listener.accept()).await;
                let Ok(Ok((mut stream, _))) = accept else {
                    break;
                };

                let request = read_http_request(&mut stream).await.unwrap();
                let request_line = request.lines().next().unwrap_or_default();
                let response_body = if request_line.contains("/v2/vectordb/collections/has") {
                    json!({"code": 0, "data": {"has": *has_collection.lock().unwrap()}})
                } else if request_line.contains("/v2/vectordb/collections/create") {
                    *has_collection.lock().unwrap() = true;
                    json!({"code": 0})
                } else if request_line.contains("/v2/vectordb/entities/insert")
                    || request_line.contains("/v2/vectordb/entities/upsert")
                    || request_line.contains("/v2/vectordb/entities/delete")
                {
                    json!({"code": 0})
                } else if request_line.contains("/v2/vectordb/collections/get_stats") {
                    json!({"code": 0, "data": {"rowCount": 0}})
                } else {
                    json!({"code": 404, "message": "not found"})
                };
                let body = response_body.to_string();
                let response = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                stream.write_all(response.as_bytes()).await.unwrap();
            }
        });

        MockHttpServer {
            base_url: format!("http://{addr}"),
            handle,
        }
    }

    async fn spawn_delayed_has_collection_server(delay: Duration) -> MockHttpServer {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let Ok(Ok((mut stream, _))) =
                tokio::time::timeout(MOCK_SERVER_IDLE_TIMEOUT, listener.accept()).await
            else {
                return;
            };
            tokio::time::sleep(delay).await;
            let _ = read_http_request(&mut stream).await;
            let body = json!({"code": 0, "data": {"has": false}}).to_string();
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(response.as_bytes()).await.unwrap();
        });

        MockHttpServer {
            base_url: format!("http://{addr}"),
            handle,
        }
    }

    async fn read_http_request(stream: &mut tokio::net::TcpStream) -> io::Result<String> {
        let mut buffer = Vec::new();
        let mut temp = [0_u8; 1024];
        let mut content_length = None;

        loop {
            let read = stream.read(&mut temp).await?;
            if read == 0 {
                break;
            }
            buffer.extend_from_slice(&temp[..read]);

            if let Some(header_end) = find_header_end(&buffer) {
                if content_length.is_none() {
                    let headers = String::from_utf8_lossy(&buffer[..header_end]);
                    content_length = headers.lines().find_map(|line| {
                        let (name, value) = line.split_once(':')?;
                        if name.eq_ignore_ascii_case("content-length") {
                            value.trim().parse::<usize>().ok()
                        } else {
                            None
                        }
                    });
                }

                let body_len = buffer.len() - header_end - 4;
                if body_len >= content_length.unwrap_or(0) {
                    break;
                }
            }
        }

        Ok(String::from_utf8_lossy(&buffer).into_owned())
    }

    fn find_header_end(buffer: &[u8]) -> Option<usize> {
        buffer.windows(4).position(|window| window == b"\r\n\r\n")
    }

    #[test]
    fn test_default_limit() {
        assert_eq!(default_limit(), 10);
    }

    #[test]
    fn test_completed_nonzero_status_does_not_request_live_rows() {
        let status = IndexStatus {
            total_files: 1274,
            processed_files: 1274,
            total_chunks: 33345,
            embeddings_generated: 33345,
            vectors_inserted: 33345,
            status: IndexState::Completed,
        };

        assert!(!should_request_live_rows(&status));
        assert!(!can_apply_live_rows(&status, false));
    }

    #[test]
    fn test_index_params_default_force() {
        let json = r#"{"path": "/tmp/test"}"#;
        let params: IndexCodebaseParams = serde_json::from_str(json).unwrap();
        assert!(!params.force);
    }

    #[test]
    fn test_search_params_default_limit() {
        let json = r#"{"path": "/tmp/test", "query": "find main function"}"#;
        let params: SearchCodeParams = serde_json::from_str(json).unwrap();
        assert_eq!(params.limit, 10);
        assert!(params.extensions.is_empty());
        assert!(!params.allow_degraded);
    }

    #[test]
    fn test_codebase_tools_creation() {
        let tools = CodebaseTools::default();
        let all_tools = tools.router().list_all();
        assert_eq!(all_tools.len(), 8); // index_codebase, update_index, search_code, get_indexing_status, clear_index, list_collections, collection_stats, drop_collection
    }

    #[tokio::test]
    async fn test_search_code_returns_results_from_milvus() {
        let milvus = spawn_mock_milvus_server(serde_json::json!({
            "code": 0,
            "data": [[
                {
                    "id": "chunk-1",
                    "distance": 0.95,
                    "content": "fn main() {}",
                    "metadata": {
                        "file_path": "/repo/src/main.rs",
                        "relative_path": "src/main.rs",
                        "start_line": 1,
                        "end_line": 3,
                        "language": "rust"
                    }
                },
                {
                    "id": "chunk-2",
                    "distance": 0.75,
                    "content": "fn helper() {}",
                    "metadata": {
                        "file_path": "/repo/src/lib.rs",
                        "relative_path": "src/lib.rs",
                        "start_line": 10,
                        "end_line": 12,
                        "language": "rust"
                    }
                }
            ]]
        }))
        .await;
        let embedding = spawn_mock_embedding_server(serde_json::json!({
            "data": [{"embedding": [0.1, 0.2, 0.3]}],
            "model": "test",
            "usage": {"prompt_tokens": 5, "total_tokens": 5}
        }))
        .await;

        let repo_dir = tempdir().unwrap();
        let config = Config {
            embedding_url: embedding.base_url.clone(),
            embedding_model: "test".to_string(),
            milvus_url: milvus.base_url.clone(),
            ..Config::default()
        };
        let embedder = crate::embedding::Embedder::Http(TestEmbeddingClient::new(
            TestEmbeddingConfig::from_config(&config),
        ));
        let vector_store = crate::vectordb::VectorStore::Milvus(
            crate::vectordb::MilvusClient::new(&config.milvus_url, None),
        );
        let tools = CodebaseTools::with_state(create_shared_state_with_components(
            config,
            embedder,
            vector_store,
        ));

        let Json(results) = tools
            .search_code(Parameters(SearchCodeParams {
                path: repo_dir.path().to_string_lossy().into_owned(),
                query: "main function".to_string(),
                limit: 2,
                extensions: Vec::new(),
                allow_degraded: true,
            }))
            .await
            .unwrap();

        assert_eq!(results.count, 2);
        assert!(results.degraded);
        assert!(!results.backend_errors.is_empty());
        assert_eq!(
            results.results[0].file_path,
            PathBuf::from("/repo/src/main.rs")
        );
        assert_eq!(results.results[0].content, "fn main() {}");
        assert_eq!(results.results[0].score, 1.0 / 61.0);

        embedding.wait().await;
        milvus.wait().await;
    }

    #[tokio::test]
    async fn test_search_code_rejects_zero_limit() {
        let repo_dir = tempdir().unwrap();
        let tools = CodebaseTools::new();

        let err = match tools
            .search_code(Parameters(SearchCodeParams {
                path: repo_dir.path().to_string_lossy().into_owned(),
                query: "main function".to_string(),
                limit: 0,
                extensions: Vec::new(),
                allow_degraded: false,
            }))
            .await
        {
            Ok(_) => panic!("expected search_code to reject zero limit"),
            Err(err) => err,
        };

        assert!(err.to_string().contains("Limit must be greater than 0"));
    }

    #[tokio::test]
    async fn test_search_code_rejects_nonexistent_path() {
        let tools = CodebaseTools::new();

        let err = match tools
            .search_code(Parameters(SearchCodeParams {
                path: "/nonexistent/path".to_string(),
                query: "main function".to_string(),
                limit: 10,
                extensions: Vec::new(),
                allow_degraded: false,
            }))
            .await
        {
            Ok(_) => panic!("expected search_code to reject nonexistent path"),
            Err(err) => err,
        };

        assert!(err.to_string().contains("does not exist"));
    }

    #[tokio::test]
    async fn test_search_code_returns_lexical_hits() {
        let repo_dir = tempdir().unwrap();
        let cache_dir = tempdir().unwrap();
        let _cache_guard = set_test_cache_dir_async(cache_dir.path()).await;
        let lexical_index = LexicalIndex::create(repo_dir.path()).unwrap();
        lexical_index
            .insert_chunks(&[crate::types::CodeChunk {
                id: "chunk-lexical".to_string(),
                content: "fn calculate_score(value: i32) -> i32 { value + 1 }".to_string(),
                file_path: repo_dir.path().join("src/lib.rs"),
                relative_path: "src/lib.rs".to_string(),
                start_line: 1,
                end_line: 1,
                language: "rust".to_string(),
            }])
            .unwrap();

        let config = Config::default();
        let tools = CodebaseTools::with_state(create_shared_state_with_components(
            config,
            crate::embedding::Embedder::Disabled,
            crate::vectordb::VectorStore::Local(crate::vectordb::LocalStore::new()),
        ));

        let Json(results) = tools
            .search_code(Parameters(SearchCodeParams {
                path: repo_dir.path().to_string_lossy().into_owned(),
                query: "calculate_score".to_string(),
                limit: 5,
                extensions: Vec::new(),
                allow_degraded: true,
            }))
            .await
            .unwrap();

        assert_eq!(results.count, 1);
        assert!(results.degraded);
        assert_eq!(results.backend_errors, vec!["vector backend disabled"]);
        assert_eq!(results.results[0].relative_path, "src/lib.rs");
        assert_eq!(
            results.results[0].file_path,
            repo_dir.path().join("src/lib.rs")
        );
        assert!(results.results[0].score > 0.0);
    }

    #[tokio::test]
    async fn test_search_code_fails_closed_when_vector_backend_disabled() {
        let repo_dir = tempdir().unwrap();
        let cache_dir = tempdir().unwrap();
        let _cache_guard = set_test_cache_dir_async(cache_dir.path()).await;
        let lexical_index = LexicalIndex::create(repo_dir.path()).unwrap();
        lexical_index
            .insert_chunks(&[crate::types::CodeChunk {
                id: "chunk-lexical".to_string(),
                content: "fn calculate_score(value: i32) -> i32 { value + 1 }".to_string(),
                file_path: repo_dir.path().join("src/lib.rs"),
                relative_path: "src/lib.rs".to_string(),
                start_line: 1,
                end_line: 1,
                language: "rust".to_string(),
            }])
            .unwrap();

        let tools = CodebaseTools::with_state(create_shared_state_with_components(
            Config::default(),
            crate::embedding::Embedder::Disabled,
            crate::vectordb::VectorStore::Local(crate::vectordb::LocalStore::new()),
        ));

        let err = match tools
            .search_code(Parameters(SearchCodeParams {
                path: repo_dir.path().to_string_lossy().into_owned(),
                query: "calculate_score".to_string(),
                limit: 5,
                extensions: Vec::new(),
                allow_degraded: false,
            }))
            .await
        {
            Ok(_) => panic!("expected disabled vector backend to fail closed"),
            Err(err) => err,
        };
        assert!(err.to_string().contains("vector backend disabled"));
    }

    #[tokio::test]
    async fn test_search_code_fails_closed_when_lexical_index_missing() {
        let milvus = spawn_mock_milvus_server(serde_json::json!({
            "code": 0,
            "data": [[
                {
                    "id": "chunk-1",
                    "distance": 0.95,
                    "content": "fn main() {}",
                    "metadata": {
                        "file_path": "/repo/src/main.rs",
                        "relative_path": "src/main.rs",
                        "start_line": 1,
                        "end_line": 3,
                        "language": "rust"
                    }
                }
            ]]
        }))
        .await;
        let embedding = spawn_mock_embedding_server(serde_json::json!({
            "data": [{"embedding": [0.1, 0.2, 0.3]}],
            "model": "test",
            "usage": {"prompt_tokens": 5, "total_tokens": 5}
        }))
        .await;
        let repo_dir = tempdir().unwrap();
        let config = Config {
            embedding_url: embedding.base_url.clone(),
            embedding_model: "test".to_string(),
            milvus_url: milvus.base_url.clone(),
            ..Config::default()
        };
        let tools = CodebaseTools::with_state(create_shared_state_with_components(
            config.clone(),
            crate::embedding::Embedder::Http(TestEmbeddingClient::new(
                TestEmbeddingConfig::from_config(&config),
            )),
            crate::vectordb::VectorStore::Milvus(crate::vectordb::MilvusClient::new(
                &config.milvus_url,
                None,
            )),
        ));

        let err = match tools
            .search_code(Parameters(SearchCodeParams {
                path: repo_dir.path().to_string_lossy().into_owned(),
                query: "main function".to_string(),
                limit: 2,
                extensions: Vec::new(),
                allow_degraded: false,
            }))
            .await
        {
            Ok(_) => panic!("expected missing lexical index to fail closed"),
            Err(err) => err,
        };
        assert!(err.to_string().contains("lexical backend disabled"));
        embedding.wait().await;
        milvus.wait().await;
    }

    #[tokio::test]
    async fn test_get_indexing_status_surfaces_stats_error() {
        let milvus = spawn_mock_json_server_map_with_limit(
            HashMap::from([
                (
                    "/v2/vectordb/collections/has",
                    serde_json::json!({"code": 0, "data": {"has": true}}),
                ),
                (
                    "/v2/vectordb/collections/get_stats",
                    serde_json::json!({
                        "code": 500,
                        "message": "stats backend down"
                    }),
                ),
            ]),
            2,
        )
        .await;
        let repo_dir = tempdir().unwrap();
        let state = create_shared_state_with_components(
            Config {
                milvus_url: milvus.base_url.clone(),
                ..Config::default()
            },
            crate::embedding::Embedder::Disabled,
            crate::vectordb::VectorStore::Milvus(crate::vectordb::MilvusClient::new(
                &milvus.base_url,
                None,
            )),
        );
        let tools = CodebaseTools::with_state(state);

        let err = match tools
            .get_indexing_status(Parameters(GetIndexingStatusParams {
                path: repo_dir.path().to_string_lossy().into_owned(),
            }))
            .await
        {
            Ok(_) => panic!("expected collection_stats error to surface"),
            Err(err) => err,
        };
        assert!(err.to_string().contains("stats backend down"));
        milvus.wait().await;
    }

    #[tokio::test]
    async fn test_get_indexing_status_missing_collection_is_idle() {
        let milvus = spawn_mock_json_server_map_with_limit(
            HashMap::from([(
                "/v2/vectordb/collections/has",
                serde_json::json!({"code": 0, "data": {"has": false}}),
            )]),
            1,
        )
        .await;
        let repo_dir = tempdir().unwrap();
        let state = create_shared_state_with_components(
            Config {
                milvus_url: milvus.base_url.clone(),
                ..Config::default()
            },
            crate::embedding::Embedder::Disabled,
            crate::vectordb::VectorStore::Milvus(crate::vectordb::MilvusClient::new(
                &milvus.base_url,
                None,
            )),
        );
        let tools = CodebaseTools::with_state(state);

        let Json(status) = tools
            .get_indexing_status(Parameters(GetIndexingStatusParams {
                path: repo_dir.path().to_string_lossy().into_owned(),
            }))
            .await
            .unwrap();
        assert_eq!(status.status, IndexState::Idle);
        milvus.wait().await;
    }

    #[tokio::test]
    async fn test_get_indexing_status_missing_collection_resets_stale_status() {
        let milvus = spawn_mock_json_server_map_with_limit(
            HashMap::from([(
                "/v2/vectordb/collections/has",
                serde_json::json!({"code": 0, "data": {"has": false}}),
            )]),
            1,
        )
        .await;
        let repo_dir = tempdir().unwrap();
        let state = create_shared_state_with_components(
            Config {
                milvus_url: milvus.base_url.clone(),
                ..Config::default()
            },
            crate::embedding::Embedder::Disabled,
            crate::vectordb::VectorStore::Milvus(crate::vectordb::MilvusClient::new(
                &milvus.base_url,
                None,
            )),
        );
        let path = repo_dir.path().to_path_buf();
        state.set_status(
            path.clone(),
            IndexStatus {
                total_files: 7,
                processed_files: 7,
                total_chunks: 48_999,
                embeddings_generated: 48_999,
                vectors_inserted: 48_999,
                status: IndexState::Completed,
            },
        );
        let tools = CodebaseTools::with_state(state);

        let Json(status) = tools
            .get_indexing_status(Parameters(GetIndexingStatusParams {
                path: path.to_string_lossy().into_owned(),
            }))
            .await
            .unwrap();
        assert_eq!(status.status, IndexState::Idle);
        assert_eq!(status.total_files, 0);
        assert_eq!(status.processed_files, 0);
        assert_eq!(status.total_chunks, 0);
        assert_eq!(status.embeddings_generated, 0);
        assert_eq!(status.vectors_inserted, 0);
        milvus.wait().await;
    }

    #[tokio::test]
    async fn test_get_indexing_status_preserves_indexing_when_collection_missing() {
        let milvus = spawn_mock_json_server_map_with_limit(HashMap::new(), 0).await;
        let repo_dir = tempdir().unwrap();
        let state = create_shared_state_with_components(
            Config {
                milvus_url: milvus.base_url.clone(),
                ..Config::default()
            },
            crate::embedding::Embedder::Disabled,
            crate::vectordb::VectorStore::Milvus(crate::vectordb::MilvusClient::new(
                &milvus.base_url,
                None,
            )),
        );
        let path = repo_dir.path().to_path_buf();
        state.set_status(
            path.clone(),
            IndexStatus {
                processed_files: 3,
                status: IndexState::Indexing,
                ..IndexStatus::default()
            },
        );
        let tools = CodebaseTools::with_state(state);

        let Json(status) = tools
            .get_indexing_status(Parameters(GetIndexingStatusParams {
                path: path.to_string_lossy().into_owned(),
            }))
            .await
            .unwrap();
        assert_eq!(status.status, IndexState::Indexing);
        assert_eq!(status.processed_files, 3);
        milvus.wait().await;
    }

    #[tokio::test]
    async fn test_get_indexing_status_preserves_failed_when_collection_missing() {
        let milvus = spawn_mock_json_server_map_with_limit(HashMap::new(), 0).await;
        let repo_dir = tempdir().unwrap();
        let state = create_shared_state_with_components(
            Config {
                milvus_url: milvus.base_url.clone(),
                ..Config::default()
            },
            crate::embedding::Embedder::Disabled,
            crate::vectordb::VectorStore::Milvus(crate::vectordb::MilvusClient::new(
                &milvus.base_url,
                None,
            )),
        );
        let path = repo_dir.path().to_path_buf();
        state.set_status(
            path.clone(),
            IndexStatus {
                status: IndexState::Failed,
                ..IndexStatus::default()
            },
        );
        let tools = CodebaseTools::with_state(state);

        let Json(status) = tools
            .get_indexing_status(Parameters(GetIndexingStatusParams {
                path: path.to_string_lossy().into_owned(),
            }))
            .await
            .unwrap();
        assert_eq!(status.status, IndexState::Failed);
        milvus.wait().await;
    }

    #[tokio::test]
    async fn test_get_indexing_status_rereads_status_after_collection_check() {
        let milvus = spawn_delayed_has_collection_server(Duration::from_millis(150)).await;
        let repo_dir = tempdir().unwrap();
        let state = create_shared_state_with_components(
            Config {
                milvus_url: milvus.base_url.clone(),
                ..Config::default()
            },
            crate::embedding::Embedder::Disabled,
            crate::vectordb::VectorStore::Milvus(crate::vectordb::MilvusClient::new(
                &milvus.base_url,
                None,
            )),
        );
        let path = repo_dir.path().to_path_buf();
        state.set_status(
            path.clone(),
            IndexStatus {
                vectors_inserted: 1,
                status: IndexState::Completed,
                ..IndexStatus::default()
            },
        );
        let tools = CodebaseTools::with_state(state.clone());

        let updater = tokio::spawn({
            let state = state.clone();
            let path = path.clone();
            async move {
                tokio::time::sleep(Duration::from_millis(50)).await;
                state.set_status(
                    path,
                    IndexStatus {
                        total_files: 2,
                        status: IndexState::Completed,
                        ..IndexStatus::default()
                    },
                );
            }
        });

        let Json(status) = tools
            .get_indexing_status(Parameters(GetIndexingStatusParams {
                path: path.to_string_lossy().into_owned(),
            }))
            .await
            .unwrap();
        updater.await.unwrap();

        assert_eq!(status.status, IndexState::Completed);
        assert_eq!(status.total_files, 2);
        assert_eq!(status.vectors_inserted, 0);
        milvus.wait().await;
    }

    #[tokio::test]
    async fn test_get_indexing_status_preserves_lexical_completed_when_collection_missing() {
        let milvus = spawn_mock_json_server_map_with_limit(
            HashMap::from([(
                "/v2/vectordb/collections/has",
                serde_json::json!({"code": 0, "data": {"has": false}}),
            )]),
            1,
        )
        .await;
        let repo_dir = tempdir().unwrap();
        let state = create_shared_state_with_components(
            Config {
                milvus_url: milvus.base_url.clone(),
                ..Config::default()
            },
            crate::embedding::Embedder::Disabled,
            crate::vectordb::VectorStore::Milvus(crate::vectordb::MilvusClient::new(
                &milvus.base_url,
                None,
            )),
        );
        let path = repo_dir.path().to_path_buf();
        state.set_status(
            path.clone(),
            IndexStatus {
                total_files: 2,
                processed_files: 2,
                total_chunks: 1,
                status: IndexState::Completed,
                ..IndexStatus::default()
            },
        );
        let tools = CodebaseTools::with_state(state);

        let Json(status) = tools
            .get_indexing_status(Parameters(GetIndexingStatusParams {
                path: path.to_string_lossy().into_owned(),
            }))
            .await
            .unwrap();
        assert_eq!(status.status, IndexState::Completed);
        assert_eq!(status.vectors_inserted, 0);
        milvus.wait().await;
    }

    #[tokio::test]
    async fn test_get_indexing_status_surfaces_has_collection_error() {
        let milvus = spawn_mock_json_server_map_with_limit(
            HashMap::from([(
                "/v2/vectordb/collections/has",
                serde_json::json!({
                    "code": 500,
                    "message": "has backend down"
                }),
            )]),
            1,
        )
        .await;
        let repo_dir = tempdir().unwrap();
        let state = create_shared_state_with_components(
            Config {
                milvus_url: milvus.base_url.clone(),
                ..Config::default()
            },
            crate::embedding::Embedder::Disabled,
            crate::vectordb::VectorStore::Milvus(crate::vectordb::MilvusClient::new(
                &milvus.base_url,
                None,
            )),
        );
        let tools = CodebaseTools::with_state(state);

        let err = match tools
            .get_indexing_status(Parameters(GetIndexingStatusParams {
                path: repo_dir.path().to_string_lossy().into_owned(),
            }))
            .await
        {
            Ok(_) => panic!("expected has_collection error to surface"),
            Err(err) => err,
        };
        assert!(err.to_string().contains("has backend down"));
        milvus.wait().await;
    }

    #[tokio::test]
    async fn test_list_collections_surfaces_stats_error() {
        let milvus = spawn_mock_json_server_map_with_limit(
            HashMap::from([
                (
                    "/v2/vectordb/collections/list",
                    serde_json::json!({"code": 0, "data": ["code_chunks_test"]}),
                ),
                (
                    "/v2/vectordb/collections/get_stats",
                    serde_json::json!({"code": 500, "message": "stats backend down"}),
                ),
            ]),
            2,
        )
        .await;
        let state = create_shared_state_with_components(
            Config {
                milvus_url: milvus.base_url.clone(),
                ..Config::default()
            },
            crate::embedding::Embedder::Disabled,
            crate::vectordb::VectorStore::Milvus(crate::vectordb::MilvusClient::new(
                &milvus.base_url,
                None,
            )),
        );
        let tools = CodebaseTools::with_state(state);

        let err = match tools
            .list_collections(Parameters(ListCollectionsParams {}))
            .await
        {
            Ok(_) => panic!("expected collection_stats error to surface"),
            Err(err) => err,
        };
        assert!(err.to_string().contains("stats backend down"));
        milvus.wait().await;
    }

    #[tokio::test]
    async fn test_index_codebase_updates_shared_status() {
        let milvus = spawn_stateful_milvus_status_server().await;
        let embedding = spawn_mock_embedding_server(serde_json::json!({
            "data": [{"embedding": [0.1, 0.2, 0.3]}],
            "model": "test",
            "usage": {"prompt_tokens": 5, "total_tokens": 5}
        }))
        .await;

        let repo_dir = tempdir().unwrap();
        let cache_dir = tempdir().unwrap();
        let _cache_guard = set_test_cache_dir_async(cache_dir.path()).await;
        std::fs::write(
            repo_dir.path().join("main.py"),
            "def add(a, b):\n    return a + b\n",
        )
        .unwrap();

        let config = Config {
            embedding_url: embedding.base_url.clone(),
            embedding_model: "test".to_string(),
            milvus_url: milvus.base_url.clone(),
            embedding_dimension: 3,
            ..Config::default()
        };
        let make_state = |cfg: Config| {
            let embedder = crate::embedding::Embedder::Http(TestEmbeddingClient::new(
                TestEmbeddingConfig::from_config(&cfg),
            ));
            let vector_store = crate::vectordb::VectorStore::Milvus(
                crate::vectordb::MilvusClient::new(&cfg.milvus_url, None),
            );
            create_shared_state_with_components(cfg, embedder, vector_store)
        };
        let tools = CodebaseTools::with_state(make_state(config.clone()));

        let Json(result) = tools
            .index_codebase(Parameters(IndexCodebaseParams {
                path: repo_dir.path().to_string_lossy().into_owned(),
                force: true,
            }))
            .await
            .unwrap();

        assert!(result.success);

        let fresh_tools = CodebaseTools::with_state(make_state(config));
        let Json(status) = fresh_tools
            .get_indexing_status(Parameters(GetIndexingStatusParams {
                path: repo_dir.path().to_string_lossy().into_owned(),
            }))
            .await
            .unwrap();

        assert_eq!(status.status, crate::types::IndexState::Completed);
        assert_eq!(status.processed_files, 1);
        assert_eq!(status.total_chunks, 1);
        assert_eq!(status.embeddings_generated, 1);
        assert_eq!(status.vectors_inserted, 1);

        embedding.wait().await;
        milvus.wait().await;
    }

    #[tokio::test]
    async fn test_get_indexing_status_raises_stale_counters_from_live_rows() {
        let milvus = spawn_mock_json_server_map_with_limit(
            HashMap::from([
                (
                    "/v2/vectordb/collections/has",
                    serde_json::json!({"code": 0, "data": {"has": true}}),
                ),
                (
                    "/v2/vectordb/collections/get_stats",
                    serde_json::json!({
                        "code": 0,
                        "data": {"rowCount": 48999}
                    }),
                ),
            ]),
            2,
        )
        .await;

        let repo_dir = tempdir().unwrap();
        let config = Config {
            milvus_url: milvus.base_url.clone(),
            ..Config::default()
        };
        let state = create_shared_state_with_components(
            config,
            crate::embedding::Embedder::Disabled,
            crate::vectordb::VectorStore::Milvus(crate::vectordb::MilvusClient::new(
                &milvus.base_url,
                None,
            )),
        );
        state.set_status(
            repo_dir.path().to_path_buf(),
            IndexStatus {
                total_files: 0,
                processed_files: 0,
                total_chunks: 47999,
                embeddings_generated: 47999,
                vectors_inserted: 47999,
                status: IndexState::Idle,
            },
        );
        let tools = CodebaseTools::with_state(state);

        let Json(status) = tools
            .get_indexing_status(Parameters(GetIndexingStatusParams {
                path: repo_dir.path().to_string_lossy().into_owned(),
            }))
            .await
            .unwrap();

        assert_eq!(status.status, IndexState::Completed);
        assert_eq!(status.total_chunks, 48999);
        assert_eq!(status.embeddings_generated, 48999);
        assert_eq!(status.vectors_inserted, 48999);

        milvus.wait().await;
    }

    #[tokio::test]
    async fn test_get_indexing_status_does_not_lower_counters_during_stats_lag() {
        let milvus = spawn_mock_json_server_map_with_limit(
            HashMap::from([
                (
                    "/v2/vectordb/collections/has",
                    serde_json::json!({"code": 0, "data": {"has": true}}),
                ),
                (
                    "/v2/vectordb/collections/get_stats",
                    serde_json::json!({
                        "code": 0,
                        "data": {"rowCount": 47999}
                    }),
                ),
            ]),
            2,
        )
        .await;

        let repo_dir = tempdir().unwrap();
        let config = Config {
            milvus_url: milvus.base_url.clone(),
            ..Config::default()
        };
        let state = create_shared_state_with_components(
            config,
            crate::embedding::Embedder::Disabled,
            crate::vectordb::VectorStore::Milvus(crate::vectordb::MilvusClient::new(
                &milvus.base_url,
                None,
            )),
        );
        state.set_status(
            repo_dir.path().to_path_buf(),
            IndexStatus {
                total_files: 1824,
                processed_files: 1824,
                total_chunks: 48999,
                embeddings_generated: 48999,
                vectors_inserted: 48999,
                status: IndexState::Idle,
            },
        );
        let tools = CodebaseTools::with_state(state);

        let Json(status) = tools
            .get_indexing_status(Parameters(GetIndexingStatusParams {
                path: repo_dir.path().to_string_lossy().into_owned(),
            }))
            .await
            .unwrap();

        assert_eq!(status.total_chunks, 48999);
        assert_eq!(status.embeddings_generated, 48999);
        assert_eq!(status.vectors_inserted, 48999);

        milvus.wait().await;
    }

    #[tokio::test]
    async fn test_get_indexing_status_preserves_failed_status_when_live_rows_exist() {
        let milvus = spawn_mock_json_server_map_with_limit(
            HashMap::from([
                (
                    "/v2/vectordb/collections/has",
                    serde_json::json!({"code": 0, "data": {"has": true}}),
                ),
                (
                    "/v2/vectordb/collections/get_stats",
                    serde_json::json!({
                        "code": 0,
                        "data": {"rowCount": 48999}
                    }),
                ),
            ]),
            2,
        )
        .await;

        let repo_dir = tempdir().unwrap();
        let config = Config {
            milvus_url: milvus.base_url.clone(),
            ..Config::default()
        };
        let state = create_shared_state_with_components(
            config,
            crate::embedding::Embedder::Disabled,
            crate::vectordb::VectorStore::Milvus(crate::vectordb::MilvusClient::new(
                &milvus.base_url,
                None,
            )),
        );
        state.set_status(
            repo_dir.path().to_path_buf(),
            IndexStatus {
                total_files: 1824,
                processed_files: 1800,
                total_chunks: 47000,
                embeddings_generated: 47000,
                vectors_inserted: 47000,
                status: IndexState::Failed,
            },
        );
        let tools = CodebaseTools::with_state(state);

        let Json(status) = tools
            .get_indexing_status(Parameters(GetIndexingStatusParams {
                path: repo_dir.path().to_string_lossy().into_owned(),
            }))
            .await
            .unwrap();

        assert_eq!(status.status, IndexState::Failed);
        assert_eq!(status.total_chunks, 47000);
        assert_eq!(status.embeddings_generated, 47000);
        assert_eq!(status.vectors_inserted, 47000);

        milvus.handle.abort();
    }

    #[tokio::test]
    async fn test_status_mirror_does_not_clobber_persisted_completed_status() {
        let repo_dir = tempdir().unwrap();
        let path = repo_dir.path().to_path_buf();
        let config = Config::default();
        let shared = create_shared_state_with_components(
            config.clone(),
            crate::embedding::Embedder::Disabled,
            crate::vectordb::VectorStore::Local(crate::vectordb::LocalStore::new()),
        );
        let completed = IndexStatus {
            total_files: 4,
            processed_files: 4,
            total_chunks: 9,
            embeddings_generated: 9,
            vectors_inserted: 9,
            status: crate::types::IndexState::Completed,
        };
        shared
            .manifest_store
            .write_status(&path, &completed)
            .unwrap();

        let splitter = CodeSplitter::new(SplitterConfig {
            root_path: path.clone(),
            max_chunk_bytes: config.chunk_size,
            overlap_lines: config.chunk_overlap / 80,
            ..SplitterConfig::default()
        });
        let indexer_state = Arc::new(IndexerState::new(
            CodeWalker::new(),
            splitter,
            crate::embedding::Embedder::Disabled,
            crate::vectordb::VectorStore::Local(crate::vectordb::LocalStore::new()),
            config.embedding_dimension,
        ));

        let mirror = mirror_index_status(shared.clone(), indexer_state, path.clone());
        tokio::time::sleep(Duration::from_millis(75)).await;
        mirror.abort();

        let persisted = shared.manifest_store.load_status(&path).unwrap().unwrap();
        assert_eq!(persisted.total_files, completed.total_files);
        assert_eq!(persisted.total_chunks, completed.total_chunks);
        assert_eq!(persisted.status, crate::types::IndexState::Completed);
    }
}
