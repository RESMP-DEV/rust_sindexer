//! High-performance parallel codebase indexer.
//!
//! Pipeline: walk → split (rayon) → embed (batched) → insert (streamed).
//! When embeddings are disabled, only the lexical index is populated.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};
use futures::stream::{FuturesUnordered, StreamExt};
use rayon::prelude::*;
use tokio::sync::RwLock;
use tokio::task;
use tracing::{debug, info, instrument, warn};

use super::manifest::{diff_manifest_against_files, FileFingerprint, IndexInputs, ManifestStore};
use super::state::SharedState;
use crate::embedding::{Embedder, EmbeddingClient, EmbeddingConfig};
use crate::lexical::LexicalIndex;
use crate::splitter::{CodeSplitter, Config as SplitterConfig};
use crate::types::{CodeChunk, EmbeddingVector, IndexState, IndexStatus};
use crate::usage::IndexPartialCounts;
use crate::vectordb::client::milvus_id_for_chunk_id;
use crate::vectordb::{
    collection_name_from_path, InsertRow, LocalStore, MilvusClient, VectorStore,
};
use crate::walker::CodeWalker;

/// Live-rows reconciliation helpers shared by the MCP wrappers and the CLI
/// verbs, so the two paths cannot drift (see tools.rs / cli.rs call sites).
/// Whether `status` alone justifies querying live row counts: idle, or a
/// completed status whose counters never left zero.
pub fn should_request_live_rows(status: &IndexStatus) -> bool {
    match status.status {
        IndexState::Idle => true,
        IndexState::Completed => {
            status.vectors_inserted == 0
                || status.embeddings_generated == 0
                || status.total_chunks == 0
        }
        IndexState::Indexing | IndexState::Failed => false,
    }
}

/// Whether freshly fetched live rows may be folded into `status`: only idle
/// or completed states qualify, and a completed status accepts them when the
/// request originated from idle or its counters never left zero.
pub fn can_apply_live_rows(status: &IndexStatus, requested_from_idle: bool) -> bool {
    match status.status {
        IndexState::Idle => true,
        IndexState::Completed => {
            requested_from_idle
                || status.vectors_inserted == 0
                || status.embeddings_generated == 0
                || status.total_chunks == 0
        }
        IndexState::Indexing | IndexState::Failed => false,
    }
}

/// Convert a u64 live row count to usize, saturating at `usize::MAX`.
pub fn checked_live_row_count(row_count: u64) -> usize {
    match usize::try_from(row_count) {
        Ok(count) => count,
        Err(_) => {
            tracing::warn!(row_count, "live row count exceeds usize; capping");
            usize::MAX
        }
    }
}

/// Build a per-run IndexerState from the shared state (splitter sized from
/// config, embedder + vector store matching the configured backends).
pub fn create_indexer_state(state: &SharedState, root_path: &Path) -> Arc<IndexerState> {
    let config = &state.config;
    let splitter = CodeSplitter::new(SplitterConfig {
        root_path: root_path.to_path_buf(),
        max_chunk_bytes: config.chunk_size,
        overlap_lines: config.chunk_overlap / 80,
        ..SplitterConfig::default()
    });

    let embedder = if state.embedder.is_enabled() {
        let rate_limiter =
            crate::embedding::RateLimiter::new(config.embedding_rpm, config.embedding_tpm);
        Embedder::Http(EmbeddingClient::with_rate_limiter(
            EmbeddingConfig::from_config(config),
            rate_limiter,
        ))
    } else {
        Embedder::Disabled
    };

    let vector_store = if matches!(state.vector_store, VectorStore::Milvus(_)) {
        VectorStore::Milvus(MilvusClient::new(
            &config.milvus_url,
            config.milvus_token.clone(),
        ))
    } else {
        VectorStore::Local(LocalStore::new())
    };

    Arc::new(IndexerState::with_concurrency(
        CodeWalker::from_config(config),
        splitter,
        embedder,
        vector_store,
        config.embedding_dimension,
        config.concurrency,
    ))
}

const EMBEDDING_BATCH_SIZE: usize = 32;
const MILVUS_BATCH_SIZE: usize = 500;
const FILE_PARALLEL_CHUNK_SIZE: usize = 64;

#[derive(Debug, Clone)]
pub struct IndexResult {
    pub files_processed: usize,
    pub chunks_created: usize,
    pub embeddings_generated: usize,
    pub vectors_inserted: usize,
    pub duration_ms: u64,
    pub warnings: Vec<String>,
    pub lexical_only: bool,
}

/// Index failure carrying the run's partial progress, so usage telemetry
/// records what the run actually completed instead of fabricated zeros.
/// Downcastable off the returned `anyhow::Error` by the CLI/MCP wrappers.
#[derive(Debug)]
pub struct IndexRunError {
    pub message: String,
    pub progress: IndexPartialCounts,
}

impl std::fmt::Display for IndexRunError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for IndexRunError {}

fn index_run_error(
    message: impl Into<String>,
    files_processed: usize,
    chunks_created: usize,
    embeddings_generated: usize,
    vectors_inserted: usize,
) -> anyhow::Error {
    anyhow::Error::new(IndexRunError {
        message: message.into(),
        progress: IndexPartialCounts {
            files_processed: Some(files_processed),
            chunks_created: Some(chunks_created),
            embeddings_generated: Some(embeddings_generated),
            vectors_inserted: Some(vectors_inserted),
        },
    })
}

pub struct IndexerState {
    pub indexing_status: Arc<RwLock<IndexStatus>>,
    pub walker: Arc<CodeWalker>,
    pub splitter: Arc<CodeSplitter>,
    pub embedder: Arc<Embedder>,
    pub vector_store: Arc<VectorStore>,
    pub manifest_store: ManifestStore,
    pub embedding_dimension: usize,
    pub concurrency: usize,
}

impl IndexerState {
    pub fn new(
        walker: CodeWalker,
        splitter: CodeSplitter,
        embedder: Embedder,
        vector_store: VectorStore,
        embedding_dimension: usize,
    ) -> Self {
        Self::with_concurrency(
            walker,
            splitter,
            embedder,
            vector_store,
            embedding_dimension,
            16,
        )
    }

    pub fn with_concurrency(
        walker: CodeWalker,
        splitter: CodeSplitter,
        embedder: Embedder,
        vector_store: VectorStore,
        embedding_dimension: usize,
        concurrency: usize,
    ) -> Self {
        Self {
            indexing_status: Arc::new(RwLock::new(IndexStatus::default())),
            walker: Arc::new(walker),
            splitter: Arc::new(splitter),
            embedder: Arc::new(embedder),
            vector_store: Arc::new(vector_store),
            manifest_store: ManifestStore,
            embedding_dimension,
            concurrency: concurrency.max(1),
        }
    }

    pub async fn get_status(&self) -> IndexStatus {
        self.indexing_status.read().await.clone()
    }
}

#[instrument(skip(state), fields(path = %path.display()))]
pub async fn index_codebase(state: &IndexerState, path: &Path, force: bool) -> Result<IndexResult> {
    run_index_codebase(state, path, force, false).await
}

#[instrument(skip(state), fields(path = %path.display()))]
pub async fn update_codebase_index(state: &IndexerState, path: &Path) -> Result<IndexResult> {
    run_index_codebase(state, path, false, true).await
}

async fn run_index_codebase(
    state: &IndexerState,
    path: &Path,
    force: bool,
    incremental_only: bool,
) -> Result<IndexResult> {
    let action = if incremental_only { "update" } else { "index" };
    crate::exclusions::check_access(path, action)?;
    let start = Instant::now();
    let mut warnings = Vec::new();
    {
        let status = state.indexing_status.read().await;
        if status.status == IndexState::Indexing && (!force || incremental_only) {
            anyhow::bail!("Indexing already in progress");
        }
    }
    let embeddings_enabled = state.embedder.is_enabled();
    let previous_status_before_index = if force {
        None
    } else {
        match state.manifest_store.load_status(path) {
            Ok(status) => status,
            Err(error) => {
                let mut status = state.indexing_status.write().await;
                if status.status != IndexState::Indexing {
                    status.status = IndexState::Failed;
                }
                return Err(error).context("Failed to load index status");
            }
        }
    };

    {
        let mut status = state.indexing_status.write().await;
        *status = IndexStatus {
            total_files: 0,
            processed_files: 0,
            total_chunks: 0,
            embeddings_generated: 0,
            vectors_inserted: 0,
            status: IndexState::Indexing,
        };
        let _ = state.manifest_store.write_status(path, &status);
    }

    info!("Starting codebase indexing at {}", path.display());

    let collection_name = collection_name_from_path(path);
    let index_inputs = IndexInputs::from_splitter_and_walker(
        state.splitter.config(),
        &state.walker.extensions,
        &state.walker.ignore_patterns,
        state.walker.max_file_size,
        state.walker.follow_symlinks,
        state.embedder.passage_prefix(),
        state.embedding_dimension,
    );

    // Phase 1: Walk files
    let files = match state.walker.walk(path).await {
        Ok(files) => files,
        Err(e) => {
            update_status_failed(state, path).await;
            return Err(e).context("Failed to walk codebase");
        }
    };

    let total_files = files.len();
    info!("Discovered {} files in codebase", total_files);

    let previous_manifest = match state.manifest_store.load(path) {
        Ok(previous) => previous,
        Err(e) => {
            update_status_failed(state, path).await;
            return Err(e).context("Failed to load index manifest");
        }
    };

    let mut full_reindex = force;
    let mut files_to_index = files.clone();
    let mut stale_relative_paths = Vec::new();
    let mut previous_chunk_ids: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut cached_fingerprints: Option<Vec<FileFingerprint>> = None;
    let mut rebuild_lexical = false;

    if !force {
        match previous_manifest.as_ref() {
            Some(previous) if previous.matches_index_inputs(&collection_name, &index_inputs) => {
                let (diff, fingerprints) = match diff_manifest_against_files(
                    previous,
                    path,
                    &collection_name,
                    &index_inputs,
                    &files,
                ) {
                    Ok(result) => result,
                    Err(e) => {
                        update_status_failed(state, path).await;
                        return Err(e).context("Failed to diff index manifest");
                    }
                };

                cached_fingerprints = Some(fingerprints);

                if embeddings_enabled {
                    let collection_exists =
                        match state.vector_store.has_collection(&collection_name).await {
                            Ok(exists) => exists,
                            Err(e) => {
                                update_status_failed(state, path).await;
                                return Err(e).context("Failed to check vector collection");
                            }
                        };
                    if !collection_exists {
                        warn!(
                            collection = %collection_name,
                            "Scoped vector collection is missing; rebuilding this codebase index"
                        );
                        warnings.push(format!(
                        "scoped vector collection {collection_name} was missing; rebuilt this codebase index"
                    ));
                        full_reindex = true;
                    }
                }

                if !full_reindex {
                    // The lexical cache is keyed by the normalized checkout
                    // path, while a scoped collection name is not. A path
                    // spelling change can therefore leave the manifest and
                    // vector collection valid while the Tantivy digest moves.
                    // Verify the lexical artifact independently: acknowledging
                    // an unchanged update without it leaves search lexical-blind,
                    // and an incremental update would only write changed files.
                    let lexical_ready = match LexicalIndex::exists(path) {
                        Ok(exists) => exists,
                        Err(e) => {
                            update_status_failed(state, path).await;
                            return Err(e).context("Failed to check lexical index");
                        }
                    };
                    if !lexical_ready {
                        rebuild_lexical = true;
                        warn!(path = %path.display(), "Lexical index is missing; rebuilding it from all files");
                        warnings
                            .push("lexical index was missing; rebuilt from all files".to_string());
                    }
                }

                if diff.is_empty() && !full_reindex && !rebuild_lexical {
                    let previous_status = match &previous_status_before_index {
                        Some(status) => status.clone(),
                        None => IndexStatus::default(),
                    };
                    let vectors_inserted = if embeddings_enabled {
                        if let Some(count) = completed_vector_count(&previous_status) {
                            count
                        } else {
                            match vector_row_count(state, &collection_name).await {
                                Ok(count) => count,
                                Err(err) => {
                                    update_status_failed(state, path).await;
                                    return Err(err);
                                }
                            }
                        }
                    } else {
                        0
                    };
                    {
                        let mut status = state.indexing_status.write().await;
                        status.total_files = total_files;
                    }
                    update_status_completed_counts(
                        state,
                        path,
                        previous_status.total_chunks,
                        previous_status.embeddings_generated,
                        vectors_inserted,
                    )
                    .await;
                    return Ok(IndexResult {
                        files_processed: 0,
                        chunks_created: 0,
                        embeddings_generated: 0,
                        vectors_inserted,
                        duration_ms: start.elapsed().as_millis() as u64,
                        warnings: vec!["already up to date".to_string()],
                        lexical_only: !embeddings_enabled,
                    });
                }

                if !full_reindex {
                    if !rebuild_lexical {
                        let changed_relative_paths = diff
                            .added
                            .iter()
                            .chain(diff.modified.iter())
                            .cloned()
                            .collect::<BTreeSet<_>>();
                        files_to_index = files
                            .iter()
                            .filter(|file_path| {
                                changed_relative_paths.contains(&relative_path(path, file_path))
                            })
                            .cloned()
                            .collect();
                    }

                    // A lexical rebuild indexes every file, but the vector
                    // collection and manifest survive it. Carry the previous
                    // chunk IDs and the modified/deleted paths in both cases:
                    // deleted chunks must still be tombstoned, and unchanged
                    // chunks must be refreshed with upsert instead of being
                    // inserted again under the same primary key.
                    previous_chunk_ids = previous
                        .files
                        .iter()
                        .filter_map(|file| {
                            file.chunk_ids
                                .clone()
                                .map(|ids| (file.relative_path.clone(), ids))
                        })
                        .collect();
                    stale_relative_paths = diff
                        .deleted
                        .iter()
                        .chain(diff.modified.iter())
                        .cloned()
                        .collect();
                }
            }
            Some(_) => {
                warn!(path = %path.display(), "Index manifest is incompatible; rebuilding this codebase index");
                warnings.push(
                    "index manifest was incompatible; rebuilt this codebase index".to_string(),
                );
                full_reindex = true;
            }
            None => {
                warn!(path = %path.display(), "Index manifest is missing; rebuilding this codebase index");
                warnings
                    .push("index manifest was missing; rebuilt this codebase index".to_string());
                full_reindex = true;
            }
        }
    }

    if embeddings_enabled {
        if let Err(e) = prepare_vector_index(state, &collection_name, full_reindex).await {
            update_status_failed(state, path).await;
            return Err(e).context("Failed to prepare vector collection");
        }
    }

    if let Err(e) = prepare_lexical_index(path, &stale_relative_paths, full_reindex).await {
        update_status_failed(state, path).await;
        return Err(e).context("Failed to prepare lexical index");
    }

    {
        let mut status = state.indexing_status.write().await;
        status.total_files = files_to_index.len();
    }

    if files_to_index.is_empty() {
        let indexed_relative_paths = BTreeSet::new();
        if embeddings_enabled && !full_reindex {
            if let Err(e) = delete_stale_vectors(
                state,
                &collection_name,
                &stale_relative_paths,
                &previous_chunk_ids,
                &BTreeMap::new(),
            )
            .await
            {
                update_status_failed(state, path).await;
                return Err(e);
            }
        }
        if let Err(e) = write_manifest(
            state,
            path,
            ManifestWrite {
                collection_name: &collection_name,
                index_inputs: &index_inputs,
                files: &files,
                indexed_relative_paths: &indexed_relative_paths,
                cached_fingerprints: cached_fingerprints.take(),
                current_chunk_ids_by_path: &BTreeMap::new(),
                previous_chunk_ids: &previous_chunk_ids,
            },
        ) {
            update_status_failed(state, path).await;
            return Err(e).context("Failed to write index manifest");
        }

        let vectors_inserted = if embeddings_enabled {
            match vector_row_count(state, &collection_name).await {
                Ok(count) => count,
                Err(err) => {
                    update_status_failed(state, path).await;
                    return Err(err);
                }
            }
        } else {
            0
        };
        {
            let mut status = state.indexing_status.write().await;
            status.total_files = total_files;
        }
        update_status_completed_counts(
            state,
            path,
            if embeddings_enabled {
                vectors_inserted
            } else {
                0
            },
            if embeddings_enabled {
                vectors_inserted
            } else {
                0
            },
            vectors_inserted,
        )
        .await;
        return Ok(IndexResult {
            files_processed: 0,
            chunks_created: 0,
            embeddings_generated: 0,
            vectors_inserted: 0,
            duration_ms: start.elapsed().as_millis() as u64,
            warnings,
            lexical_only: !embeddings_enabled,
        });
    }

    // Phase 2: Split files into chunks (rayon)
    let processed_files = Arc::new(AtomicUsize::new(0));
    let splitter = state.splitter.clone();
    let status_ref = state.indexing_status.clone();
    let processed_ref = processed_files.clone();

    let chunk_results: Vec<Result<Vec<CodeChunk>, String>> = files_to_index
        .par_chunks(FILE_PARALLEL_CHUNK_SIZE)
        .flat_map(|file_batch| {
            file_batch
                .par_iter()
                .map(|file_path| match splitter.split_file(file_path) {
                    Ok(chunks) => {
                        let count = processed_ref.fetch_add(1, Ordering::Relaxed) + 1;
                        if count.is_multiple_of(10) {
                            if let Ok(mut status) = status_ref.try_write() {
                                status.processed_files = count;
                                let snapshot = status.clone();
                                drop(status);
                                let _ = state.manifest_store.write_status(path, &snapshot);
                            }
                        }
                        Ok(chunks)
                    }
                    Err(e) => {
                        debug!("Failed to split {}: {}", file_path.display(), e);
                        Err(format!("Failed to split {}: {}", file_path.display(), e))
                    }
                })
        })
        .collect();

    let mut all_chunks = Vec::new();
    for result in chunk_results {
        match result {
            Ok(chunks) => all_chunks.extend(chunks),
            Err(warning) => warnings.push(warning),
        }
    }

    let total_chunks = all_chunks.len();
    let current_chunk_ids_by_path = chunk_ids_by_path(&all_chunks);
    let indexed_relative_paths = files_to_index
        .iter()
        .map(|file_path| relative_path(path, file_path))
        .collect::<BTreeSet<_>>();

    if embeddings_enabled && !full_reindex {
        if let Err(e) = delete_stale_vectors(
            state,
            &collection_name,
            &stale_relative_paths,
            &previous_chunk_ids,
            &current_chunk_ids_by_path,
        )
        .await
        {
            update_status_failed(state, path).await;
            return Err(e);
        }
    }

    info!(
        "Split {} files into {} chunks ({} warnings)",
        files_to_index.len(),
        total_chunks,
        warnings.len()
    );

    {
        let mut status = state.indexing_status.write().await;
        status.processed_files = files_to_index.len();
        status.total_chunks = total_chunks;
        let _ = state.manifest_store.write_status(path, &status);
    }

    // Phase 3: Lexical index + embedding pipeline run concurrently
    let lexical_chunks = all_chunks.clone();
    let lexical_path = path.to_path_buf();
    let lexical_handle = task::spawn_blocking(move || -> Result<()> {
        let lexical_index = LexicalIndex::create(&lexical_path)?;
        lexical_index.insert_chunks(&lexical_chunks)?;
        Ok(())
    });

    let existing_row_ids: Arc<BTreeSet<i64>> = if embeddings_enabled && !full_reindex {
        // A lexical rebuild re-indexes unchanged files too, so every previous
        // primary key that survives must be refreshed rather than inserted
        // again. A normal incremental update only touches changed paths.
        let mut existing = BTreeSet::new();
        if rebuild_lexical {
            for ids in previous_chunk_ids.values() {
                existing.extend(ids.iter().map(|id| milvus_id_for_chunk_id(id)));
            }
        } else {
            for relative_path in &stale_relative_paths {
                if let Some(ids) = previous_chunk_ids.get(relative_path) {
                    existing.extend(ids.iter().map(|id| milvus_id_for_chunk_id(id)));
                }
            }
        }
        Arc::new(existing)
    } else {
        Arc::new(BTreeSet::new())
    };

    let split_warnings = warnings.clone();
    let files_to_index_count = files_to_index.len();
    let embedding_handle = async {
        if total_chunks == 0 || !embeddings_enabled {
            return Ok((0usize, 0usize, Vec::new()));
        }

        let embedder = state.embedder.clone();
        let vector_store = state.vector_store.clone();

        let chunk_batches: Vec<_> = all_chunks.chunks(EMBEDDING_BATCH_SIZE).collect();
        let num_embedding_batches = chunk_batches.len();
        info!(
            "Streaming embeddings + inserts in {} batches of {}",
            num_embedding_batches, EMBEDDING_BATCH_SIZE
        );

        let semaphore = Arc::new(tokio::sync::Semaphore::new(state.concurrency));
        let mut batch_handles = FuturesUnordered::new();
        let mut batch_failures = Vec::new();
        let mut embedding_warnings = Vec::new();
        let mut embeddings_generated = 0usize;
        let mut vectors_inserted = 0usize;

        for batch in chunk_batches {
            let batch_chunks: Vec<CodeChunk> = batch.to_vec();
            let emb = embedder.clone();
            let vs = vector_store.clone();
            let collection = collection_name.clone();
            let existing_ids = existing_row_ids.clone();
            let permit = semaphore.clone().acquire_owned().await?;

            batch_handles.push(tokio::spawn(async move {
                let (embedded_chunks, warnings) =
                    embed_chunks_lossy(emb.as_ref(), batch_chunks).await;
                let embedded = embedded_chunks.len();
                let insert_rows: Vec<InsertRow> = embedded_chunks
                    .into_iter()
                    .map(|(chunk, embedding)| InsertRow {
                        id: milvus_id_for_chunk_id(&chunk.id),
                        content: chunk.content.clone(),
                        vector: embedding.vector,
                        metadata: serde_json::json!({
                            "file_path": chunk.file_path,
                            "relative_path": chunk.relative_path,
                            "start_line": chunk.start_line,
                            "end_line": chunk.end_line,
                            "language": chunk.language,
                        }),
                    })
                    .collect();

                // A modified file can retain a stable chunk ID. Refresh those
                // primary keys with upsert so Milvus cannot retain the old row
                // and append a duplicate; genuinely new IDs use insert.
                let mut inserted = 0usize;
                let (refresh_rows, new_rows): (Vec<_>, Vec<_>) = insert_rows
                    .into_iter()
                    .partition(|row| existing_ids.contains(&row.id));
                for rows in refresh_rows.chunks(MILVUS_BATCH_SIZE) {
                    inserted += vs.upsert_batch(&collection, rows).await?;
                }
                for rows in new_rows.chunks(MILVUS_BATCH_SIZE) {
                    inserted += vs.insert_batch(&collection, rows).await?;
                }

                drop(permit);
                Ok::<(usize, usize, Vec<String>), anyhow::Error>((embedded, inserted, warnings))
            }));

            if batch_handles.len() >= state.concurrency {
                if let Some(handle) = batch_handles.next().await {
                    record_embedding_batch_result(
                        handle,
                        state,
                        path,
                        &mut embeddings_generated,
                        &mut vectors_inserted,
                        &mut embedding_warnings,
                        &mut batch_failures,
                    )
                    .await;
                }
            }
        }

        while let Some(handle) = batch_handles.next().await {
            record_embedding_batch_result(
                handle,
                state,
                path,
                &mut embeddings_generated,
                &mut vectors_inserted,
                &mut embedding_warnings,
                &mut batch_failures,
            )
            .await;
        }

        if !batch_failures.is_empty() {
            return Err(index_run_error(
                format!(
                    "Streaming index failed after inserting {} vectors: {}",
                    vectors_inserted,
                    batch_failures.join("; ")
                ),
                files_to_index_count,
                total_chunks,
                embeddings_generated,
                vectors_inserted,
            ));
        }

        if embeddings_generated == 0 {
            return Err(index_run_error(
                "Failed to generate any embeddings",
                files_to_index_count,
                total_chunks,
                embeddings_generated,
                vectors_inserted,
            ));
        }

        if vectors_inserted == 0 {
            let mut all_warnings = split_warnings.clone();
            all_warnings.extend(embedding_warnings.clone());
            return Err(index_run_error(
                format!(
                    "Generated {} chunks and {} embeddings, but inserted 0 vectors{}",
                    total_chunks,
                    embeddings_generated,
                    if all_warnings.is_empty() {
                        String::new()
                    } else {
                        format!(" ({})", all_warnings.join("; "))
                    }
                ),
                files_to_index_count,
                total_chunks,
                embeddings_generated,
                vectors_inserted,
            ));
        }

        Ok((embeddings_generated, vectors_inserted, embedding_warnings))
    };

    let (lexical_result, embedding_result) = tokio::join!(lexical_handle, embedding_handle);

    if let Err(e) = lexical_result
        .context("Lexical index task panicked")
        .and_then(|r| r)
    {
        update_status_failed(state, path).await;
        return Err(IndexRunError {
            message: format!("Failed to update lexical index: {e:#}"),
            progress: IndexPartialCounts {
                files_processed: Some(files_to_index_count),
                chunks_created: Some(total_chunks),
                embeddings_generated: None,
                vectors_inserted: None,
            },
        }
        .into());
    }

    let (embeddings_generated, vectors_inserted, mut embedding_warnings) = match embedding_result {
        Ok(counts) => counts,
        Err(e) => {
            update_status_failed(state, path).await;
            return Err(e);
        }
    };
    warnings.append(&mut embedding_warnings);
    if embeddings_enabled {
        let row_count = match vector_row_count(state, &collection_name).await {
            Ok(row_count) => row_count,
            Err(err) => {
                // Index mutations are already committed (lexical + vector),
                // so persist the manifest before surfacing the stats error;
                // otherwise the next incremental update cannot delete chunks
                // from files added in this run.
                let return_err = if let Err(manifest_err) = write_manifest(
                    state,
                    path,
                    ManifestWrite {
                        collection_name: &collection_name,
                        index_inputs: &index_inputs,
                        files: &files,
                        indexed_relative_paths: &indexed_relative_paths,
                        cached_fingerprints: cached_fingerprints.take(),
                        current_chunk_ids_by_path: &current_chunk_ids_by_path,
                        previous_chunk_ids: &previous_chunk_ids,
                    },
                ) {
                    warn!(
                        error = %manifest_err,
                        "Failed to persist the applied index manifest after a vector stats error"
                    );
                    let message = anyhow::anyhow!(
                        "{err:#}; additionally failed to persist the applied index manifest: {manifest_err:#}"
                    );
                    index_run_error(
                        message.to_string(),
                        files_to_index_count,
                        total_chunks,
                        embeddings_generated,
                        vectors_inserted,
                    )
                } else {
                    index_run_error(
                        format!("{err:#}"),
                        files_to_index_count,
                        total_chunks,
                        embeddings_generated,
                        vectors_inserted,
                    )
                };
                update_status_failed(state, path).await;
                return Err(return_err);
            }
        };
        if full_reindex && row_count != vectors_inserted {
            warnings.push(format!(
                "Vector store stats report {} rows after {} accepted inserts; preserving the insert response count",
                row_count, vectors_inserted
            ));
        }
    }
    if embeddings_enabled && vectors_inserted < embeddings_generated {
        warnings.push(format!(
            "Vector store accepted {} rows for {} generated embeddings",
            vectors_inserted, embeddings_generated
        ));
    }

    let completed_chunks = if embeddings_enabled && !full_reindex {
        vectors_inserted
    } else {
        total_chunks
    };
    let completed_embeddings = if embeddings_enabled && !full_reindex {
        vectors_inserted
    } else {
        embeddings_generated
    };

    if let Err(e) = write_manifest(
        state,
        path,
        ManifestWrite {
            collection_name: &collection_name,
            index_inputs: &index_inputs,
            files: &files,
            indexed_relative_paths: &indexed_relative_paths,
            cached_fingerprints: cached_fingerprints.take(),
            current_chunk_ids_by_path: &current_chunk_ids_by_path,
            previous_chunk_ids: &previous_chunk_ids,
        },
    ) {
        update_status_failed(state, path).await;
        return Err(index_run_error(
            format!("Failed to write index manifest: {e:#}"),
            files_to_index_count,
            total_chunks,
            embeddings_generated,
            vectors_inserted,
        ));
    }

    {
        let mut status = state.indexing_status.write().await;
        status.total_files = total_files;
    }
    update_status_completed_counts(
        state,
        path,
        completed_chunks,
        completed_embeddings,
        vectors_inserted,
    )
    .await;

    let duration_ms = start.elapsed().as_millis() as u64;
    info!(
        "Indexing completed in {}ms: {} files, {} chunks, {} vectors (lexical_only={})",
        duration_ms, total_files, total_chunks, vectors_inserted, !embeddings_enabled
    );

    Ok(IndexResult {
        files_processed: files_to_index.len(),
        chunks_created: total_chunks,
        embeddings_generated,
        vectors_inserted,
        duration_ms,
        warnings,
        lexical_only: !embeddings_enabled,
    })
}

pub fn spawn_index_codebase(
    state: Arc<IndexerState>,
    path: std::path::PathBuf,
    force: bool,
) -> tokio::task::JoinHandle<Result<IndexResult>> {
    tokio::spawn(async move { index_codebase(&state, &path, force).await })
}

async fn record_embedding_batch_result(
    handle: std::result::Result<
        anyhow::Result<(usize, usize, Vec<String>)>,
        tokio::task::JoinError,
    >,
    state: &IndexerState,
    path: &Path,
    embeddings_generated: &mut usize,
    vectors_inserted: &mut usize,
    embedding_warnings: &mut Vec<String>,
    batch_failures: &mut Vec<String>,
) {
    match handle {
        Ok(Ok((embedded, inserted, mut warnings))) => {
            *embeddings_generated += embedded;
            *vectors_inserted += inserted;
            embedding_warnings.append(&mut warnings);
            info!(
                "Streaming progress: embeddings_generated={} vectors_inserted={}",
                *embeddings_generated, *vectors_inserted
            );
            let mut status = state.indexing_status.write().await;
            status.embeddings_generated = *embeddings_generated;
            status.vectors_inserted = *vectors_inserted;
            let _ = state.manifest_store.write_status(path, &status);
        }
        Ok(Err(e)) => {
            warn!("Streaming batch failed: {}", e);
            batch_failures.push(format!("Streaming batch failed: {}", e));
        }
        Err(e) => {
            warn!("Streaming batch task panicked: {}", e);
            batch_failures.push(format!("Streaming batch task panicked: {}", e));
        }
    }
}

async fn embed_chunks_lossy(
    embedder: &Embedder,
    chunks: Vec<CodeChunk>,
) -> (Vec<(CodeChunk, EmbeddingVector)>, Vec<String>) {
    let mut pending = vec![chunks];
    let mut embedded_chunks = Vec::new();
    let mut warnings = Vec::new();

    while let Some(batch) = pending.pop() {
        if batch.is_empty() {
            continue;
        }

        let batch_size = batch.len();
        let texts: Vec<String> = batch.iter().map(|chunk| chunk.content.clone()).collect();
        match embedder.embed_batch(&texts).await {
            Ok(embeddings) if embeddings.len() == batch_size => {
                embedded_chunks.extend(batch.into_iter().zip(embeddings));
            }
            Ok(embeddings) => {
                let err = format!(
                    "embedding API returned {} results for {} inputs",
                    embeddings.len(),
                    batch_size
                );
                split_or_skip_embedding_batch(batch, err, &mut pending, &mut warnings);
            }
            Err(err) => {
                split_or_skip_embedding_batch(batch, err.to_string(), &mut pending, &mut warnings);
            }
        }
    }

    (embedded_chunks, warnings)
}

fn split_or_skip_embedding_batch(
    mut batch: Vec<CodeChunk>,
    err: String,
    pending: &mut Vec<Vec<CodeChunk>>,
    warnings: &mut Vec<String>,
) {
    if batch.len() == 1 {
        let chunk = batch.pop().expect("single chunk exists");
        warnings.push(format!(
            "Skipped embedding for {}:{}-{}: {}",
            chunk.relative_path, chunk.start_line, chunk.end_line, err
        ));
        return;
    }

    warn!(
        error = %err,
        batch_size = batch.len(),
        "Embedding batch failed; splitting batch to isolate unembeddable chunks"
    );
    let right = batch.split_off(batch.len() / 2);
    pending.push(right);
    pending.push(batch);
}

async fn update_status_failed(state: &IndexerState, path: &Path) {
    let mut status = state.indexing_status.write().await;
    status.status = IndexState::Failed;
    let _ = state.manifest_store.write_status(path, &status);
}

async fn update_status_completed_counts(
    state: &IndexerState,
    path: &Path,
    chunks: usize,
    embeddings_generated: usize,
    vectors_inserted: usize,
) {
    let mut status = state.indexing_status.write().await;
    status.total_chunks = chunks;
    status.processed_files = status.total_files;
    status.embeddings_generated = embeddings_generated;
    status.vectors_inserted = vectors_inserted;
    status.status = IndexState::Completed;
    let _ = state.manifest_store.write_status(path, &status);
}

async fn vector_row_count(state: &IndexerState, collection_name: &str) -> Result<usize> {
    let stats = state
        .vector_store
        .collection_stats(collection_name)
        .await
        .map_err(|err| {
            anyhow::anyhow!(
                "failed to read vector row count for collection {collection_name}: {err}"
            )
        })?;
    Ok(checked_vector_row_count(stats.row_count))
}

fn completed_vector_count(status: &IndexStatus) -> Option<usize> {
    (matches!(status.status, IndexState::Completed | IndexState::Failed)
        && status.vectors_inserted > 0)
        .then_some(status.vectors_inserted)
}

fn checked_vector_row_count(row_count: u64) -> usize {
    match usize::try_from(row_count) {
        Ok(count) => count,
        Err(_) => {
            warn!(
                row_count,
                "Milvus row count exceeds this platform's usize; capping status counters"
            );
            usize::MAX
        }
    }
}

async fn prepare_vector_index(
    state: &IndexerState,
    collection_name: &str,
    full_reindex: bool,
) -> Result<()> {
    if full_reindex && state.vector_store.has_collection(collection_name).await? {
        state.vector_store.drop_collection(collection_name).await?;
    }

    if !state.vector_store.has_collection(collection_name).await? {
        state
            .vector_store
            .create_collection(collection_name, state.embedding_dimension)
            .await?;
    }

    Ok(())
}

async fn prepare_lexical_index(
    path: &Path,
    stale_relative_paths: &[String],
    full_reindex: bool,
) -> Result<()> {
    let lexical_index = LexicalIndex::create(path)?;
    if full_reindex {
        lexical_index.clear()?;
    } else {
        lexical_index.delete_by_paths(stale_relative_paths)?;
    }
    Ok(())
}

/// Everything the manifest writer needs beyond the store and root path.
struct ManifestWrite<'a> {
    collection_name: &'a str,
    index_inputs: &'a IndexInputs,
    files: &'a [std::path::PathBuf],
    indexed_relative_paths: &'a BTreeSet<String>,
    cached_fingerprints: Option<Vec<FileFingerprint>>,
    current_chunk_ids_by_path: &'a BTreeMap<String, Vec<String>>,
    previous_chunk_ids: &'a BTreeMap<String, Vec<String>>,
}

fn write_manifest(state: &IndexerState, path: &Path, write: ManifestWrite<'_>) -> Result<()> {
    let ManifestWrite {
        collection_name,
        index_inputs,
        files,
        indexed_relative_paths,
        cached_fingerprints,
        current_chunk_ids_by_path,
        previous_chunk_ids,
    } = write;
    match cached_fingerprints {
        Some(mut fingerprints) => {
            for fingerprint in &mut fingerprints {
                fingerprint.chunk_ids = resolve_manifest_chunk_ids(
                    &fingerprint.relative_path,
                    indexed_relative_paths,
                    current_chunk_ids_by_path,
                    previous_chunk_ids,
                );
            }
            state.manifest_store.write_with_fingerprints(
                path,
                collection_name,
                index_inputs,
                fingerprints,
            )
        }
        None => state.manifest_store.write_for_files_with_chunk_ids(
            path,
            collection_name,
            index_inputs,
            files,
            current_chunk_ids_by_path,
        ),
    }
}

/// Chunk IDs to persist for one file.
///
/// A file that was not part of this run keeps the IDs recorded by the previous
/// run, so later incremental deletes stay targeted. A file that produced no
/// chunks in this run records an empty list rather than `None`, which is what
/// marks "its vectors were all deleted" instead of "unknown, delete by path".
fn resolve_manifest_chunk_ids(
    relative_path: &str,
    indexed_relative_paths: &BTreeSet<String>,
    current_chunk_ids_by_path: &BTreeMap<String, Vec<String>>,
    previous_chunk_ids: &BTreeMap<String, Vec<String>>,
) -> Option<Vec<String>> {
    if let Some(ids) = current_chunk_ids_by_path.get(relative_path) {
        return Some(ids.clone());
    }
    if indexed_relative_paths.contains(relative_path) {
        return Some(Vec::new());
    }
    previous_chunk_ids.get(relative_path).cloned()
}

fn chunk_ids_by_path(chunks: &[CodeChunk]) -> BTreeMap<String, Vec<String>> {
    let mut by_path = BTreeMap::<String, BTreeSet<String>>::new();
    for chunk in chunks {
        by_path
            .entry(chunk.relative_path.clone())
            .or_default()
            .insert(chunk.id.clone());
    }
    by_path
        .into_iter()
        .map(|(path, ids)| (path, Vec::from_iter(ids)))
        .collect()
}

/// Remove vectors that no longer exist after a partial reindex.
///
/// Modified files are deleted by primary key, not by path: a whole-file delete
/// tombstones every chunk that the very same run upserts again, so each update
/// inflates Milvus's delete log and drives endless compaction work. Files whose
/// previous chunk IDs were never recorded (older manifests, or lexical-only
/// runs) still fall back to a whole-file delete, which is correct but keeps the
/// old tombstone behavior until the next full rebuild records real IDs.
async fn delete_stale_vectors(
    state: &IndexerState,
    collection_name: &str,
    stale_relative_paths: &[String],
    previous_chunk_ids: &BTreeMap<String, Vec<String>>,
    current_chunk_ids_by_path: &BTreeMap<String, Vec<String>>,
) -> Result<()> {
    if stale_relative_paths.is_empty() {
        return Ok(());
    }

    let mut stale_chunk_ids = Vec::new();
    let mut fallback_relative_paths = Vec::new();

    for stale_path in stale_relative_paths {
        match previous_chunk_ids.get(stale_path) {
            Some(previous_ids) => {
                let current_ids = BTreeSet::from_iter(
                    current_chunk_ids_by_path
                        .get(stale_path)
                        .into_iter()
                        .flat_map(|ids| ids.iter().cloned()),
                );
                stale_chunk_ids.extend(
                    previous_ids
                        .iter()
                        .filter(|id| !current_ids.contains(*id))
                        .cloned(),
                );
            }
            None => fallback_relative_paths.push(stale_path.clone()),
        }
    }

    if !stale_chunk_ids.is_empty() {
        info!(
            collection = collection_name,
            chunk_count = stale_chunk_ids.len(),
            "deleting stale chunk vectors by primary key"
        );
        state
            .vector_store
            .delete_by_ids(collection_name, &stale_chunk_ids)
            .await
            .context("Failed to delete stale chunk vectors")?;
    }

    if !fallback_relative_paths.is_empty() {
        info!(
            collection = collection_name,
            path_count = fallback_relative_paths.len(),
            "deleting stale vectors by path for files without recorded chunk ids"
        );
        state
            .vector_store
            .delete_by_relative_paths(collection_name, &fallback_relative_paths)
            .await
            .context("Failed to delete stale vectors")?;
    }

    Ok(())
}

fn relative_path(root: &Path, file_path: &Path) -> String {
    file_path
        .strip_prefix(root)
        .unwrap_or(file_path)
        .to_string_lossy()
        .to_string()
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
    use std::fs;
    use std::io;
    use std::sync::{Arc, Mutex};

    use serde_json::json;
    use tempfile::TempDir;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    use crate::config::Config;
    use crate::embedding::{EmbeddingClient, EmbeddingConfig};
    use crate::lexical::test_support::set_test_cache_dir_async;
    use crate::splitter::{CodeSplitter, Config as SplitterConfig};
    use crate::vectordb::MilvusClient;
    use crate::walker::CodeWalker;

    struct MockHttpServer {
        base_url: String,
        handle: tokio::task::JoinHandle<()>,
    }

    #[test]
    fn test_completed_vector_count_preserves_nonzero_accepted_count() {
        let completed = IndexStatus {
            vectors_inserted: 33_345,
            status: IndexState::Completed,
            ..IndexStatus::default()
        };
        assert_eq!(completed_vector_count(&completed), Some(33_345));

        let failed = IndexStatus {
            vectors_inserted: 33_345,
            status: IndexState::Failed,
            ..IndexStatus::default()
        };
        assert_eq!(completed_vector_count(&failed), Some(33_345));

        let indexing = IndexStatus {
            vectors_inserted: 33_345,
            status: IndexState::Indexing,
            ..IndexStatus::default()
        };
        assert_eq!(completed_vector_count(&indexing), None);
        assert_eq!(
            completed_vector_count(&IndexStatus {
                status: IndexState::Completed,
                ..IndexStatus::default()
            }),
            None
        );
    }

    #[tokio::test]
    async fn test_force_index_recovers_from_malformed_persisted_status() {
        let temp_dir = TempDir::new().unwrap();
        let root = temp_dir.path();
        let cache_dir = TempDir::new().unwrap();
        let _cache_lock = set_test_cache_dir_async(cache_dir.path()).await;
        fs::create_dir_all(root.join(".sindexer")).unwrap();
        fs::write(root.join(".sindexer/index-status.json"), "{not-json").unwrap();
        fs::write(root.join("main.rs"), "pub fn alpha() -> i32 {\n    1\n}\n").unwrap();

        let state = make_lexical_indexer_state(root);
        let result = index_codebase(&state, root, true).await.unwrap();

        assert!(result.lexical_only);
        assert_eq!(result.files_processed, 1);
        assert_eq!(state.get_status().await.status, IndexState::Completed);
        let persisted = state.manifest_store.load_status(root).unwrap().unwrap();
        assert_eq!(persisted.status, IndexState::Completed);
    }

    #[tokio::test]
    async fn test_missing_collection_error_marks_failed_after_indexing_starts() {
        let temp_dir = TempDir::new().unwrap();
        let root = temp_dir.path();
        let cache_dir = TempDir::new().unwrap();
        let _cache_lock = set_test_cache_dir_async(cache_dir.path()).await;
        fs::write(root.join("main.rs"), "pub fn alpha() -> i32 {\n    1\n}\n").unwrap();

        let milvus_state = Arc::new(Mutex::new(MockMilvusState::default()));
        let milvus = spawn_stateful_mock_milvus_server(milvus_state.clone()).await;
        let embedding = spawn_dynamic_mock_embedding_server().await;
        let state = make_test_indexer_state(root, &embedding.base_url, &milvus.base_url, 4);

        index_codebase(&state, root, false).await.unwrap();
        milvus_state.lock().unwrap().has_error = true;
        let err = index_codebase(&state, root, false).await.unwrap_err();

        assert!(
            err.to_string()
                .contains("Failed to check vector collection"),
            "unexpected error: {err}"
        );
        assert_eq!(state.get_status().await.status, IndexState::Failed);

        embedding.wait().await;
        milvus.wait().await;
    }

    #[test]
    fn manifest_zero_chunk_files_do_not_inherit_previous_ids() {
        let indexed = BTreeSet::from(["empty.md".to_string(), "kept.md".to_string()]);
        let current = BTreeMap::from([("kept.md".to_string(), vec!["kept-id".to_string()])]);
        let previous = BTreeMap::from([
            ("empty.md".to_string(), vec!["old-id".to_string()]),
            ("untouched.md".to_string(), vec!["untouched-id".to_string()]),
        ]);

        assert_eq!(
            resolve_manifest_chunk_ids("empty.md", &indexed, &current, &previous),
            Some(Vec::new())
        );
        assert_eq!(
            resolve_manifest_chunk_ids("kept.md", &indexed, &current, &previous),
            Some(vec!["kept-id".to_string()])
        );
        assert_eq!(
            resolve_manifest_chunk_ids("untouched.md", &indexed, &current, &previous),
            Some(vec!["untouched-id".to_string()])
        );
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

    async fn spawn_mock_milvus_server() -> MockHttpServer {
        spawn_mock_json_server(HashMap::from([
            (
                "/v2/vectordb/collections/has",
                serde_json::json!({
                    "code": 0,
                    "data": {"has": false}
                }),
            ),
            (
                "/v2/vectordb/collections/create",
                serde_json::json!({
                    "code": 0
                }),
            ),
            (
                "/v2/vectordb/entities/insert",
                serde_json::json!({
                    "code": 0
                }),
            ),
            (
                "/v2/vectordb/entities/delete",
                serde_json::json!({
                    "code": 0
                }),
            ),
            (
                "/v2/vectordb/collections/drop",
                serde_json::json!({
                    "code": 0
                }),
            ),
            (
                "/v2/vectordb/collections/get_stats",
                serde_json::json!({
                    "code": 0,
                    "data": {"rowCount": 0}
                }),
            ),
        ]))
        .await
    }

    #[derive(Default)]
    struct MockMilvusState {
        has_collection: bool,
        has_error: bool,
        stats_error: bool,
        deletes: Vec<serde_json::Value>,
    }

    async fn spawn_stateful_mock_milvus_server(
        state: Arc<Mutex<MockMilvusState>>,
    ) -> MockHttpServer {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let handle = tokio::spawn(async move {
            loop {
                let accept =
                    tokio::time::timeout(MOCK_SERVER_IDLE_TIMEOUT, listener.accept()).await;
                let Ok(Ok((mut stream, _))) = accept else {
                    break;
                };

                let request = read_http_request(&mut stream).await.unwrap();
                let request_line = request.lines().next().unwrap_or_default();
                let request_body = request.split("\r\n\r\n").nth(1).unwrap_or_default();

                let response_body = if request_line.contains("/v2/vectordb/collections/has") {
                    if state.lock().unwrap().has_error {
                        json!({ "code": 500, "message": "has backend down" }).to_string()
                    } else {
                        let has = state.lock().unwrap().has_collection;
                        json!({ "code": 0, "data": { "has": has } }).to_string()
                    }
                } else if request_line.contains("/v2/vectordb/collections/create") {
                    state.lock().unwrap().has_collection = true;
                    json!({ "code": 0 }).to_string()
                } else if request_line.contains("/v2/vectordb/collections/drop") {
                    state.lock().unwrap().has_collection = false;
                    json!({ "code": 0 }).to_string()
                } else if request_line.contains("/v2/vectordb/collections/get_stats") {
                    if state.lock().unwrap().stats_error {
                        json!({ "code": 500, "message": "stats backend down" }).to_string()
                    } else {
                        json!({ "code": 0, "data": { "rowCount": 0 } }).to_string()
                    }
                } else if request_line.contains("/v2/vectordb/entities/insert")
                    || request_line.contains("/v2/vectordb/entities/upsert")
                    || request_line.contains("/v2/vectordb/entities/delete")
                {
                    if request_line.contains("/v2/vectordb/entities/delete") {
                        if let Ok(payload) = serde_json::from_str::<serde_json::Value>(request_body)
                        {
                            state.lock().unwrap().deletes.push(payload);
                        }
                    }
                    json!({ "code": 0 }).to_string()
                } else {
                    json!({ "code": 404, "message": "not found" }).to_string()
                };

                let status = if response_body.contains("\"code\":404") {
                    "404 Not Found"
                } else {
                    "200 OK"
                };
                let response = format!(
                    "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                    response_body.len(),
                    response_body
                );
                stream.write_all(response.as_bytes()).await.unwrap();
            }
        });

        MockHttpServer {
            base_url: format!("http://{addr}"),
            handle,
        }
    }

    /// A Milvus mock that records every delete request body, so a test can
    /// assert which rows an incremental update actually tombstones.
    async fn spawn_recording_mock_milvus_server(
        deletes: Arc<Mutex<Vec<serde_json::Value>>>,
        writes: Arc<Mutex<Vec<(String, serde_json::Value)>>>,
    ) -> MockHttpServer {
        let has_collection = Arc::new(Mutex::new(false));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let handle = tokio::spawn(async move {
            loop {
                let accept =
                    tokio::time::timeout(MOCK_SERVER_IDLE_TIMEOUT, listener.accept()).await;
                let Ok(Ok((mut stream, _))) = accept else {
                    break;
                };

                let request = read_http_request(&mut stream).await.unwrap();
                let request_line = request.lines().next().unwrap_or_default();
                let body = request.split("\r\n\r\n").nth(1).unwrap_or_default();

                let response_body = if request_line.contains("/v2/vectordb/collections/has") {
                    let has = *has_collection.lock().unwrap();
                    json!({ "code": 0, "data": { "has": has } }).to_string()
                } else if request_line.contains("/v2/vectordb/collections/create") {
                    *has_collection.lock().unwrap() = true;
                    json!({ "code": 0, "data": { "upsertCount": 1 } }).to_string()
                } else if request_line.contains("/v2/vectordb/entities/insert")
                    || request_line.contains("/v2/vectordb/entities/upsert")
                {
                    let payload = serde_json::from_str::<serde_json::Value>(body)
                        .unwrap_or_else(|_| json!({"data": []}));
                    let operation = if request_line.contains("/v2/vectordb/entities/upsert") {
                        "upsert"
                    } else {
                        "insert"
                    };
                    writes
                        .lock()
                        .unwrap()
                        .push((operation.to_string(), payload.clone()));
                    let count = payload
                        .get("data")
                        .and_then(|data| data.as_array())
                        .map(|rows| rows.len())
                        .unwrap_or(1);
                    let accepted = if operation == "upsert" {
                        json!({ "upsertCount": count })
                    } else {
                        json!({ "insertCount": count })
                    };
                    json!({ "code": 0, "data": accepted }).to_string()
                } else if request_line.contains("/v2/vectordb/entities/delete") {
                    if let Ok(payload) = serde_json::from_str::<serde_json::Value>(body) {
                        deletes.lock().unwrap().push(payload);
                    }
                    json!({ "code": 0, "data": { "deleteCount": 0 } }).to_string()
                } else if request_line.contains("/v2/vectordb/collections/get_stats") {
                    json!({ "code": 0, "data": { "rowCount": 0 } }).to_string()
                } else {
                    json!({ "code": 404, "message": "not found" }).to_string()
                };

                let status = if response_body.contains("\"code\":404") {
                    "404 Not Found"
                } else {
                    "200 OK"
                };
                let response = format!(
                    "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                    response_body.len(),
                    response_body
                );
                stream.write_all(response.as_bytes()).await.unwrap();
            }
        });

        MockHttpServer {
            base_url: format!("http://{addr}"),
            handle,
        }
    }

    async fn spawn_mock_embedding_server(response_body: serde_json::Value) -> MockHttpServer {
        spawn_mock_json_server(HashMap::from([("/v1/embeddings", response_body)])).await
    }

    async fn spawn_dynamic_mock_embedding_server() -> MockHttpServer {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let handle = tokio::spawn(async move {
            loop {
                let accept =
                    tokio::time::timeout(MOCK_SERVER_IDLE_TIMEOUT, listener.accept()).await;
                let Ok(Ok((mut stream, _))) = accept else {
                    break;
                };

                let request = read_http_request(&mut stream).await.unwrap();
                let request_line = request.lines().next().unwrap_or_default();

                let (status, response_body) = if request_line.contains("/v1/embeddings") {
                    let body = request.split("\r\n\r\n").nth(1).unwrap_or_default();
                    let input_count = serde_json::from_str::<serde_json::Value>(body)
                        .ok()
                        .and_then(|payload| {
                            payload
                                .get("input")
                                .and_then(|v| v.as_array())
                                .map(|v| v.len())
                        })
                        .unwrap_or(0);
                    let response = json!({
                        "data": (0..input_count)
                            .map(|idx| json!({ "embedding": [idx as f32 + 0.1, 0.2, 0.3, 0.4] }))
                            .collect::<Vec<_>>()
                    });
                    ("200 OK", response.to_string())
                } else {
                    (
                        "404 Not Found",
                        json!({ "code": 404, "message": "not found" }).to_string(),
                    )
                };

                let response = format!(
                    "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                    response_body.len(),
                    response_body
                );
                stream.write_all(response.as_bytes()).await.unwrap();
            }
        });

        MockHttpServer {
            base_url: format!("http://{addr}"),
            handle,
        }
    }

    async fn spawn_selective_embedding_server() -> MockHttpServer {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let handle = tokio::spawn(async move {
            loop {
                let accept =
                    tokio::time::timeout(MOCK_SERVER_IDLE_TIMEOUT, listener.accept()).await;
                let Ok(Ok((mut stream, _))) = accept else {
                    break;
                };

                let request = read_http_request(&mut stream).await.unwrap();
                let request_line = request.lines().next().unwrap_or_default();

                let (status, response_body) = if request_line.contains("/v1/embeddings") {
                    let body = request.split("\r\n\r\n").nth(1).unwrap_or_default();
                    let inputs = serde_json::from_str::<serde_json::Value>(body)
                        .ok()
                        .and_then(|payload| {
                            payload.get("input").and_then(|v| v.as_array()).cloned()
                        })
                        .unwrap_or_default();
                    let has_bad_input = inputs.iter().any(|input| {
                        input
                            .as_str()
                            .is_some_and(|text| text.contains("bad_embedding_payload"))
                    });

                    if has_bad_input {
                        (
                            "400 Bad Request",
                            json!({
                                "detail": {
                                    "message": "Failed to encode text: input too large"
                                }
                            })
                            .to_string(),
                        )
                    } else {
                        let response = json!({
                            "data": (0..inputs.len())
                                .map(|idx| json!({ "embedding": [idx as f32 + 0.1, 0.2, 0.3, 0.4] }))
                                .collect::<Vec<_>>()
                        });
                        ("200 OK", response.to_string())
                    }
                } else {
                    (
                        "404 Not Found",
                        json!({ "code": 404, "message": "not found" }).to_string(),
                    )
                };

                let response = format!(
                    "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                    response_body.len(),
                    response_body
                );
                stream.write_all(response.as_bytes()).await.unwrap();
            }
        });

        MockHttpServer {
            base_url: format!("http://{addr}"),
            handle,
        }
    }

    async fn spawn_mock_json_server(
        responses: HashMap<&'static str, serde_json::Value>,
    ) -> MockHttpServer {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let response_bodies: HashMap<&'static str, String> = responses
            .into_iter()
            .map(|(path, body)| (path, body.to_string()))
            .collect();

        let handle = tokio::spawn(async move {
            loop {
                let accept =
                    tokio::time::timeout(MOCK_SERVER_IDLE_TIMEOUT, listener.accept()).await;
                let Ok(Ok((mut stream, _))) = accept else {
                    break;
                };

                let request = read_http_request(&mut stream).await.unwrap();
                let request_line = request.lines().next().unwrap_or_default();
                let matched = response_bodies.iter().find_map(|(path, body)| {
                    request_line
                        .contains(path)
                        .then_some((*path, body.as_str()))
                });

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
            }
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

    #[tokio::test]
    async fn test_index_result_default() {
        let result = IndexResult {
            files_processed: 0,
            chunks_created: 0,
            embeddings_generated: 0,
            vectors_inserted: 0,
            duration_ms: 0,
            warnings: vec![],
            lexical_only: false,
        };
        assert_eq!(result.files_processed, 0);
    }

    fn make_test_indexer_state(
        root: &Path,
        embedding_url: &str,
        milvus_url: &str,
        dimension: usize,
    ) -> IndexerState {
        IndexerState::new(
            CodeWalker::new(),
            CodeSplitter::new(SplitterConfig {
                root_path: root.to_path_buf(),
                max_chunk_bytes: Config::default().chunk_size,
                overlap_lines: Config::default().chunk_overlap / 80,
                ..SplitterConfig::default()
            }),
            Embedder::Http(EmbeddingClient::new(EmbeddingConfig {
                url: format!("{}/v1/embeddings", embedding_url),
                model: "test".to_string(),
                batch_size: 100,
                api_key: None,
                query_prefix: String::new(),
                passage_prefix: String::new(),
            })),
            VectorStore::Milvus(MilvusClient::new(milvus_url, None)),
            dimension,
        )
    }

    fn make_lexical_indexer_state(root: &Path) -> IndexerState {
        IndexerState::new(
            CodeWalker::new(),
            CodeSplitter::new(SplitterConfig {
                root_path: root.to_path_buf(),
                max_chunk_bytes: Config::default().chunk_size,
                overlap_lines: Config::default().chunk_overlap / 80,
                ..SplitterConfig::default()
            }),
            Embedder::Disabled,
            VectorStore::Local(crate::vectordb::LocalStore::new()),
            384,
        )
    }

    #[tokio::test]
    async fn test_incremental_update_rebuilds_missing_manifest() {
        let temp_dir = TempDir::new().unwrap();
        let root = temp_dir.path();
        let cache_dir = TempDir::new().unwrap();
        let _cache_lock = set_test_cache_dir_async(cache_dir.path()).await;
        fs::write(root.join("main.py"), "def add(a, b):\n    return a + b\n").unwrap();

        let state = make_lexical_indexer_state(root);
        let result = update_codebase_index(&state, root).await.unwrap();

        assert_eq!(result.files_processed, 1);
        assert!(result
            .warnings
            .iter()
            .any(|warning| warning.contains("manifest was missing")));
        assert_eq!(state.get_status().await.status, IndexState::Completed);
        assert!(state.manifest_store.load(root).unwrap().is_some());
    }

    #[tokio::test]
    async fn test_update_status_fails_when_persisted_status_is_malformed() {
        let temp_dir = TempDir::new().unwrap();
        let root = temp_dir.path();
        fs::create_dir_all(root.join(".sindexer")).unwrap();
        fs::write(root.join(".sindexer/index-status.json"), "{not-json").unwrap();

        let state = make_lexical_indexer_state(root);
        let error = update_codebase_index(&state, root).await.unwrap_err();

        assert!(error.to_string().contains("Failed to load index status"));
        assert_eq!(state.get_status().await.status, IndexState::Failed);
        assert_eq!(
            fs::read_to_string(root.join(".sindexer/index-status.json")).unwrap(),
            "{not-json"
        );
    }

    #[tokio::test]
    async fn test_incremental_update_processes_only_changed_files() {
        let temp_dir = TempDir::new().unwrap();
        let root = temp_dir.path();
        let cache_dir = TempDir::new().unwrap();
        let _cache_lock = set_test_cache_dir_async(cache_dir.path()).await;
        let src_dir = root.join("src");
        fs::create_dir_all(&src_dir).unwrap();
        fs::write(
            src_dir.join("lib.rs"),
            "pub fn alpha() -> i32 {\n    1\n}\n",
        )
        .unwrap();
        fs::write(
            src_dir.join("main.rs"),
            "fn main() {\n    println!(\"hi\");\n}\n",
        )
        .unwrap();

        let state = make_lexical_indexer_state(root);
        let first_result = index_codebase(&state, root, false).await.unwrap();
        assert_eq!(first_result.files_processed, 2);

        fs::write(
            src_dir.join("main.rs"),
            "fn main() {\n    println!(\"incremental update\");\n}\n",
        )
        .unwrap();

        let update_result = update_codebase_index(&state, root).await.unwrap();
        assert_eq!(update_result.files_processed, 1);
        assert!(update_result.chunks_created > 0);
        let status = state.get_status().await;
        assert_eq!(status.total_files, 2);
        assert_eq!(status.processed_files, 2);

        let manifest = state.manifest_store.load(root).unwrap().unwrap();
        assert_eq!(manifest.files.len(), 2);

        let noop_result = update_codebase_index(&state, root).await.unwrap();
        assert_eq!(noop_result.files_processed, 0);
        assert_eq!(noop_result.chunks_created, 0);
        assert!(noop_result
            .warnings
            .iter()
            .any(|warning| warning.contains("already up to date")));
    }

    #[tokio::test]
    async fn test_update_rebuilds_missing_lexical_index_during_incremental_update() {
        let temp_dir = TempDir::new().unwrap();
        let root = temp_dir.path();
        let cache_dir = TempDir::new().unwrap();
        let _cache_lock = set_test_cache_dir_async(cache_dir.path()).await;
        fs::write(root.join("main.rs"), "pub fn alpha() -> i32 {\n    1\n}\n").unwrap();
        fs::write(root.join("lib.rs"), "pub fn beta() -> i32 {\n    2\n}\n").unwrap();

        let state = make_lexical_indexer_state(root);
        index_codebase(&state, root, false).await.unwrap();
        assert!(LexicalIndex::exists(root).unwrap());

        // The scoped collection name and manifest can survive a path-spelling
        // change while the Tantivy digest moves. Remove the lexical artifact
        // to reproduce that state without changing any source file.
        fs::remove_dir_all(cache_dir.path().join("sindexer").join("lexical-indexes")).unwrap();
        assert!(!LexicalIndex::exists(root).unwrap());

        // Change one file so this is a normal incremental update, not the
        // no-op path. The missing lexical artifact must still force a full
        // rebuild rather than indexing only the changed file.
        fs::write(root.join("main.rs"), "pub fn alpha() -> i32 {\n    3\n}\n").unwrap();

        let result = update_codebase_index(&state, root).await.unwrap();
        assert!(result
            .warnings
            .iter()
            .any(|warning| warning.contains("lexical index was missing")));
        assert_eq!(result.files_processed, 2);
        assert!(LexicalIndex::exists(root).unwrap());
    }

    #[tokio::test]
    async fn test_lexical_rebuild_keeps_vector_index_consistent() {
        let temp_dir = TempDir::new().unwrap();
        let root = temp_dir.path();
        let cache_dir = TempDir::new().unwrap();
        let _cache_lock = set_test_cache_dir_async(cache_dir.path()).await;
        fs::write(
            root.join("unchanged.rs"),
            "pub fn keep() -> i32 {\n    1\n}\n",
        )
        .unwrap();
        fs::write(
            root.join("changing.rs"),
            "pub fn keep_me() -> i32 {\n    1\n}\n\npub fn remove_me() -> i32 {\n    2\n}\n",
        )
        .unwrap();
        fs::write(
            root.join("deleted.rs"),
            "pub fn gone() -> i32 {\n    3\n}\n",
        )
        .unwrap();

        let deletes = Arc::new(Mutex::new(Vec::new()));
        let writes = Arc::new(Mutex::new(Vec::new()));
        let milvus = spawn_recording_mock_milvus_server(deletes.clone(), writes.clone()).await;
        let embedding = spawn_dynamic_mock_embedding_server().await;
        let state = make_test_indexer_state(root, &embedding.base_url, &milvus.base_url, 4);

        index_codebase(&state, root, false).await.unwrap();

        let first_manifest = state.manifest_store.load(root).unwrap().unwrap();
        let chunk_ids = |relative_path: &str| -> Vec<String> {
            first_manifest
                .files
                .iter()
                .find(|file| file.relative_path == relative_path)
                .and_then(|file| file.chunk_ids.clone())
                .unwrap_or_else(|| panic!("missing chunk ids for {relative_path}"))
        };
        let unchanged_ids = chunk_ids("unchanged.rs");
        let changing_ids = chunk_ids("changing.rs");
        let deleted_ids = chunk_ids("deleted.rs");
        assert_eq!(unchanged_ids.len(), 1);
        assert_eq!(changing_ids.len(), 2);
        assert_eq!(deleted_ids.len(), 1);

        // Reproduce a path-spelling change: the manifest and vector
        // collection survive while the Tantivy artifact moves.
        fs::remove_dir_all(cache_dir.path().join("sindexer").join("lexical-indexes")).unwrap();
        assert!(!LexicalIndex::exists(root).unwrap());

        // Drop one function and one file while leaving the third untouched.
        fs::write(
            root.join("changing.rs"),
            "pub fn keep_me() -> i32 {\n    1\n}\n",
        )
        .unwrap();
        fs::remove_file(root.join("deleted.rs")).unwrap();

        deletes.lock().unwrap().clear();
        writes.lock().unwrap().clear();

        let result = update_codebase_index(&state, root).await.unwrap();
        assert!(result
            .warnings
            .iter()
            .any(|warning| warning.contains("lexical index was missing")));
        assert_eq!(result.files_processed, 2);
        assert_eq!(result.vectors_inserted, 2);

        let updated_manifest = state.manifest_store.load(root).unwrap().unwrap();
        let current_changing_ids = updated_manifest
            .files
            .iter()
            .find(|file| file.relative_path == "changing.rs")
            .and_then(|file| file.chunk_ids.clone())
            .expect("updated changing.rs chunk ids");
        assert_eq!(current_changing_ids.len(), 1);

        // Modified and deleted files still tombstone their old vectors, while
        // the surviving modified chunk is not deleted by path.
        let recorded_deletes = deletes.lock().unwrap().clone();
        assert_eq!(
            recorded_deletes.len(),
            1,
            "expected one targeted delete, got {recorded_deletes:?}"
        );
        let delete_ids = recorded_deletes[0]
            .get("ids")
            .and_then(|ids| ids.as_array())
            .expect("delete by primary key");
        let deleted_id_set = delete_ids
            .iter()
            .filter_map(|id| id.as_i64())
            .collect::<BTreeSet<_>>();
        let expected_deleted = changing_ids
            .iter()
            .filter(|id| !current_changing_ids.contains(id))
            .chain(deleted_ids.iter())
            .map(|id| milvus_id_for_chunk_id(id))
            .collect::<BTreeSet<_>>();
        assert_eq!(deleted_id_set, expected_deleted);

        // Every surviving chunk already had a primary key, so all writes must
        // be upserts; insert would duplicate the unchanged and surviving rows.
        let recorded_writes = writes.lock().unwrap().clone();
        assert_eq!(
            recorded_writes.len(),
            1,
            "expected one upsert batch, got {recorded_writes:?}"
        );
        assert_eq!(recorded_writes[0].0, "upsert");
        let upserted_ids = recorded_writes[0]
            .1
            .get("data")
            .and_then(|rows| rows.as_array())
            .expect("upsert rows")
            .iter()
            .filter_map(|row| row.get("id").and_then(|id| id.as_i64()))
            .collect::<BTreeSet<_>>();
        let expected_upserts = unchanged_ids
            .iter()
            .chain(current_changing_ids.iter())
            .map(|id| milvus_id_for_chunk_id(id))
            .collect::<BTreeSet<_>>();
        assert_eq!(upserted_ids, expected_upserts);

        assert!(updated_manifest
            .files
            .iter()
            .all(|file| file.relative_path != "deleted.rs"));

        embedding.wait().await;
        milvus.wait().await;
    }

    #[tokio::test]
    async fn test_reindex_skips_unchanged_files() {
        let temp_dir = TempDir::new().unwrap();
        let root = temp_dir.path();
        let cache_dir = TempDir::new().unwrap();
        let _cache_lock = set_test_cache_dir_async(cache_dir.path()).await;
        let src_dir = root.join("src");
        fs::create_dir_all(&src_dir).unwrap();
        fs::write(
            src_dir.join("lib.rs"),
            "pub fn alpha() -> i32 {\n    1\n}\n",
        )
        .unwrap();
        fs::write(
            src_dir.join("main.rs"),
            "fn main() {\n    println!(\"hi\");\n}\n",
        )
        .unwrap();

        let milvus_state = Arc::new(Mutex::new(MockMilvusState::default()));
        let milvus = spawn_stateful_mock_milvus_server(milvus_state).await;
        let embedding = spawn_mock_embedding_server(serde_json::json!({
            "data": [
                {"embedding": [0.1, 0.2, 0.3]},
                {"embedding": [0.4, 0.5, 0.6]}
            ]
        }))
        .await;

        let state = make_test_indexer_state(root, &embedding.base_url, &milvus.base_url, 3);

        let first_result = index_codebase(&state, root, false).await.unwrap();
        assert!(first_result.files_processed >= 2);

        let manifest_path = root.join(".sindexer").join("index-manifest.json");
        assert!(manifest_path.exists());

        let second_result = index_codebase(&state, root, false).await.unwrap();
        assert_eq!(second_result.chunks_created, 0);
        assert!(
            second_result.warnings.is_empty()
                || second_result
                    .warnings
                    .iter()
                    .any(|warning| warning.contains("already up to date"))
        );
        let persisted_status = state.manifest_store.load_status(root).unwrap().unwrap();
        assert_eq!(persisted_status.total_files, 2);
        assert_eq!(persisted_status.processed_files, 2);
        assert_eq!(persisted_status.total_chunks, first_result.chunks_created);
        assert_eq!(
            persisted_status.embeddings_generated,
            first_result.embeddings_generated
        );
        assert!(manifest_path.exists());

        embedding.wait().await;
        milvus.wait().await;
    }

    #[tokio::test]
    async fn test_incremental_update_deletes_removed_chunks_by_id_not_by_path() {
        let temp_dir = TempDir::new().unwrap();
        let root = temp_dir.path();
        let cache_dir = TempDir::new().unwrap();
        let _cache_lock = set_test_cache_dir_async(cache_dir.path()).await;
        fs::write(
            root.join("changing.rs"),
            "pub fn keep_me() -> i32 {\n    1\n}\n\npub fn remove_me() -> i32 {\n    2\n}\n",
        )
        .unwrap();
        fs::write(
            root.join("deleted.rs"),
            "pub fn gone() -> i32 {\n    3\n}\n",
        )
        .unwrap();

        let deletes = Arc::new(Mutex::new(Vec::new()));
        let writes = Arc::new(Mutex::new(Vec::new()));
        let milvus = spawn_recording_mock_milvus_server(deletes.clone(), writes.clone()).await;
        let embedding = spawn_dynamic_mock_embedding_server().await;

        let state = make_test_indexer_state(root, &embedding.base_url, &milvus.base_url, 4);
        index_codebase(&state, root, false).await.unwrap();
        assert!(
            deletes.lock().unwrap().is_empty(),
            "the first full build must not delete anything"
        );

        // Drop one function and one file, so the next run must remove exactly
        // the chunks for `remove_me` and for `deleted.rs`.
        fs::write(
            root.join("changing.rs"),
            "pub fn keep_me() -> i32 {\n    1\n}\n",
        )
        .unwrap();
        fs::remove_file(root.join("deleted.rs")).unwrap();

        index_codebase(&state, root, false).await.unwrap();

        let recorded = deletes.lock().unwrap().clone();
        assert_eq!(
            recorded.len(),
            1,
            "expected one targeted delete request, got {recorded:?}"
        );
        let payload = &recorded[0];
        let ids = payload
            .get("ids")
            .and_then(|ids| ids.as_array())
            .unwrap_or_else(|| panic!("expected a primary-key delete, got {payload:?}"));
        assert!(
            !ids.is_empty(),
            "targeted delete must name the removed chunks: {payload:?}"
        );
        let filter = payload
            .get("filter")
            .and_then(|filter| filter.as_str())
            .unwrap_or_default();
        assert!(
            filter.starts_with("id in ["),
            "a modified file must not be deleted by path filter: {payload:?}"
        );
        assert!(
            !filter.contains("relative_path"),
            "a modified file must not be deleted by path filter: {payload:?}"
        );

        embedding.wait().await;
        milvus.wait().await;
    }

    #[tokio::test]
    async fn test_deleted_only_update_removes_vectors() {
        let temp_dir = TempDir::new().unwrap();
        let root = temp_dir.path();
        let cache_dir = TempDir::new().unwrap();
        let _cache_lock = set_test_cache_dir_async(cache_dir.path()).await;
        fs::write(
            root.join("deleted.rs"),
            "pub fn gone() -> i32 {\n    3\n}\n",
        )
        .unwrap();

        let deletes = Arc::new(Mutex::new(Vec::new()));
        let writes = Arc::new(Mutex::new(Vec::new()));
        let milvus = spawn_recording_mock_milvus_server(deletes.clone(), writes.clone()).await;
        let embedding = spawn_dynamic_mock_embedding_server().await;
        let state = make_test_indexer_state(root, &embedding.base_url, &milvus.base_url, 4);

        index_codebase(&state, root, false).await.unwrap();
        assert!(deletes.lock().unwrap().is_empty());
        fs::remove_file(root.join("deleted.rs")).unwrap();
        index_codebase(&state, root, false).await.unwrap();

        let recorded = deletes.lock().unwrap().clone();
        assert_eq!(recorded.len(), 1, "expected one delete, got {recorded:?}");
        assert!(
            recorded[0].get("ids").is_some(),
            "deleted-only update must use primary keys: {recorded:?}"
        );

        embedding.wait().await;
        milvus.wait().await;
    }

    #[tokio::test]
    async fn test_incremental_update_upserts_surviving_chunk_ids() {
        let temp_dir = TempDir::new().unwrap();
        let root = temp_dir.path();
        let cache_dir = TempDir::new().unwrap();
        let _cache_lock = set_test_cache_dir_async(cache_dir.path()).await;
        fs::write(
            root.join("changing.rs"),
            "pub fn keep_me() -> i32 {\n    1\n}\n\npub fn remove_me() -> i32 {\n    2\n}\n",
        )
        .unwrap();

        let deletes = Arc::new(Mutex::new(Vec::new()));
        let writes = Arc::new(Mutex::new(Vec::new()));
        let milvus = spawn_recording_mock_milvus_server(deletes.clone(), writes.clone()).await;
        let embedding = spawn_dynamic_mock_embedding_server().await;
        let state = make_test_indexer_state(root, &embedding.base_url, &milvus.base_url, 4);

        index_codebase(&state, root, false).await.unwrap();
        writes.lock().unwrap().clear();
        fs::write(
            root.join("changing.rs"),
            "pub fn keep_me() -> i32 {\n    1\n}\n",
        )
        .unwrap();
        index_codebase(&state, root, false).await.unwrap();

        let recorded_writes = writes.lock().unwrap().clone();
        assert_eq!(
            recorded_writes.len(),
            1,
            "expected one write, got {recorded_writes:?}"
        );
        assert_eq!(recorded_writes[0].0, "upsert");
        assert_eq!(
            recorded_writes[0]
                .1
                .get("data")
                .and_then(|data| data.as_array())
                .map(Vec::len),
            Some(1),
            "only the surviving chunk should be refreshed: {recorded_writes:?}"
        );

        embedding.wait().await;
        milvus.wait().await;
    }

    #[tokio::test]
    async fn test_update_after_legacy_manifest_falls_back_to_path_delete() {
        let temp_dir = TempDir::new().unwrap();
        let root = temp_dir.path();
        let cache_dir = TempDir::new().unwrap();
        let _cache_lock = set_test_cache_dir_async(cache_dir.path()).await;
        fs::write(
            root.join("main.rs"),
            "fn main() {\n    println!(\"legacy\");\n}\n",
        )
        .unwrap();

        let deletes = Arc::new(Mutex::new(Vec::new()));
        let writes = Arc::new(Mutex::new(Vec::new()));
        let milvus = spawn_recording_mock_milvus_server(deletes.clone(), writes.clone()).await;
        let embedding = spawn_dynamic_mock_embedding_server().await;

        let state = make_test_indexer_state(root, &embedding.base_url, &milvus.base_url, 4);
        index_codebase(&state, root, false).await.unwrap();

        // Simulate a manifest written before chunk IDs were tracked.
        let manifest_path = root.join(".sindexer").join("index-manifest.json");
        let mut manifest: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&manifest_path).unwrap()).unwrap();
        for file in manifest["files"]
            .as_array_mut()
            .expect("manifest files array")
        {
            file.as_object_mut().unwrap().remove("chunk_ids");
        }
        fs::write(
            &manifest_path,
            serde_json::to_string_pretty(&manifest).unwrap(),
        )
        .unwrap();

        fs::write(
            root.join("main.rs"),
            "fn main() {\n    println!(\"edited\");\n}\n",
        )
        .unwrap();
        index_codebase(&state, root, false).await.unwrap();

        let recorded = deletes.lock().unwrap().clone();
        assert_eq!(recorded.len(), 1, "expected one delete, got {recorded:?}");
        assert!(
            recorded[0].get("filter").is_some(),
            "a manifest without chunk ids must fall back to a path delete: {recorded:?}"
        );

        embedding.wait().await;
        milvus.wait().await;
    }

    #[tokio::test]
    async fn test_force_reindex_ignores_manifest() {
        let temp_dir = TempDir::new().unwrap();
        let root = temp_dir.path();
        let cache_dir = TempDir::new().unwrap();
        let _cache_lock = set_test_cache_dir_async(cache_dir.path()).await;
        let src_dir = root.join("src");
        fs::create_dir_all(&src_dir).unwrap();
        fs::write(
            src_dir.join("lib.rs"),
            "pub fn alpha() -> i32 {\n    let value = 1;\n    value\n}\n",
        )
        .unwrap();
        fs::write(
            src_dir.join("main.rs"),
            "fn main() {\n    println!(\"force reindex\");\n}\n",
        )
        .unwrap();

        let milvus_state = Arc::new(Mutex::new(MockMilvusState::default()));
        let milvus = spawn_stateful_mock_milvus_server(milvus_state).await;
        let embedding = spawn_dynamic_mock_embedding_server().await;

        let state = make_test_indexer_state(root, &embedding.base_url, &milvus.base_url, 4);

        let first_result = index_codebase(&state, root, false).await.unwrap();
        let forced_result = index_codebase(&state, root, true).await.unwrap();

        assert_eq!(first_result.files_processed, 2);
        assert!(first_result.chunks_created > 0);
        assert_eq!(forced_result.files_processed, 2);
        assert!(forced_result.chunks_created > 0);

        embedding.wait().await;
        milvus.wait().await;
    }

    #[tokio::test]
    async fn test_index_fails_when_no_vectors_are_inserted() {
        let temp_dir = TempDir::new().unwrap();
        let root = temp_dir.path();
        let cache_dir = TempDir::new().unwrap();
        let _cache_lock = set_test_cache_dir_async(cache_dir.path()).await;
        fs::write(root.join("main.py"), "def add(a, b):\n    return a + b\n").unwrap();

        let milvus = spawn_mock_json_server(HashMap::from([
            (
                "/v2/vectordb/collections/has",
                serde_json::json!({
                    "code": 0,
                    "data": {"has": false}
                }),
            ),
            (
                "/v2/vectordb/collections/create",
                serde_json::json!({
                    "code": 0
                }),
            ),
            (
                "/v2/vectordb/entities/insert",
                serde_json::json!({
                    "code": 1,
                    "message": "insert rejected"
                }),
            ),
            (
                "/v2/vectordb/entities/upsert",
                serde_json::json!({
                    "code": 1,
                    "message": "insert rejected"
                }),
            ),
            (
                "/v2/vectordb/entities/delete",
                serde_json::json!({
                    "code": 0
                }),
            ),
        ]))
        .await;
        let embedding = spawn_mock_embedding_server(serde_json::json!({
            "data": [
                {"embedding": [0.1, 0.2, 0.3]}
            ]
        }))
        .await;

        let state = make_test_indexer_state(root, &embedding.base_url, &milvus.base_url, 3);

        let err = index_codebase(&state, root, true).await.unwrap_err();
        assert!(err.to_string().contains("insert"));
        assert_eq!(state.get_status().await.status, IndexState::Failed);

        embedding.wait().await;
        milvus.wait().await;
    }

    #[tokio::test]
    async fn test_index_skips_unembeddable_chunks_after_batch_failure() {
        let temp_dir = TempDir::new().unwrap();
        let root = temp_dir.path();
        let cache_dir = TempDir::new().unwrap();
        let _cache_lock = set_test_cache_dir_async(cache_dir.path()).await;
        fs::write(root.join("good.py"), "def good():\n    return 1\n").unwrap();
        fs::write(
            root.join("bad.py"),
            "def bad():\n    return 'bad_embedding_payload'\n",
        )
        .unwrap();

        let milvus = spawn_mock_milvus_server().await;
        let embedding = spawn_selective_embedding_server().await;
        let state = make_test_indexer_state(root, &embedding.base_url, &milvus.base_url, 4);

        let result = index_codebase(&state, root, true).await.unwrap();

        assert!(result.chunks_created >= 2);
        assert!(result.embeddings_generated > 0);
        assert!(result.embeddings_generated < result.chunks_created);
        assert_eq!(result.vectors_inserted, result.embeddings_generated);
        assert!(result
            .warnings
            .iter()
            .any(|warning| warning.contains("Skipped embedding for bad.py")));
        assert_eq!(state.get_status().await.status, IndexState::Completed);

        embedding.wait().await;
        milvus.wait().await;
    }

    #[tokio::test]
    async fn test_lexical_only_indexing() {
        let temp_dir = TempDir::new().unwrap();
        let root = temp_dir.path();
        let cache_dir = TempDir::new().unwrap();
        let _cache_lock = set_test_cache_dir_async(cache_dir.path()).await;
        fs::write(root.join("main.py"), "def add(a, b):\n    return a + b\n").unwrap();

        let state = IndexerState::new(
            CodeWalker::new(),
            CodeSplitter::new(SplitterConfig {
                root_path: root.to_path_buf(),
                max_chunk_bytes: Config::default().chunk_size,
                overlap_lines: Config::default().chunk_overlap / 80,
                ..SplitterConfig::default()
            }),
            Embedder::Disabled,
            VectorStore::Local(crate::vectordb::LocalStore::new()),
            384,
        );

        let result = index_codebase(&state, root, true).await.unwrap();
        assert!(result.lexical_only);
        assert_eq!(result.embeddings_generated, 0);
        assert_eq!(result.vectors_inserted, 0);
        assert!(result.chunks_created > 0);
    }

    #[tokio::test]
    async fn test_vector_row_count_returns_live_count() {
        let milvus = spawn_mock_json_server(HashMap::from([(
            "/v2/vectordb/collections/get_stats",
            serde_json::json!({"code": 0, "data": {"rowCount": 42}}),
        )]))
        .await;
        let temp_dir = TempDir::new().unwrap();
        let state =
            make_test_indexer_state(temp_dir.path(), "http://127.0.0.1:1", &milvus.base_url, 3);

        assert_eq!(vector_row_count(&state, "col").await.unwrap(), 42);
        milvus.wait().await;
    }

    #[tokio::test]
    async fn test_vector_row_count_surfaces_backend_error() {
        let dead_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let dead_url = format!("http://{}", dead_listener.local_addr().unwrap());
        drop(dead_listener);
        let temp_dir = TempDir::new().unwrap();
        let state = make_test_indexer_state(temp_dir.path(), &dead_url, &dead_url, 3);

        let err = vector_row_count(&state, "missing_collection")
            .await
            .unwrap_err();
        assert!(err
            .to_string()
            .contains("failed to read vector row count for collection missing_collection"));
    }

    #[tokio::test]
    async fn test_index_surfaces_vector_stats_error() {
        let temp_dir = TempDir::new().unwrap();
        let root = temp_dir.path();
        let cache_dir = TempDir::new().unwrap();
        let _cache_lock = set_test_cache_dir_async(cache_dir.path()).await;
        fs::write(root.join("main.py"), "def add(a, b):\n    return a + b\n").unwrap();

        let milvus_state = Arc::new(Mutex::new(MockMilvusState {
            stats_error: true,
            ..MockMilvusState::default()
        }));
        let milvus = spawn_stateful_mock_milvus_server(milvus_state).await;
        let embedding = spawn_dynamic_mock_embedding_server().await;
        let state = make_test_indexer_state(root, &embedding.base_url, &milvus.base_url, 4);

        let err = index_codebase(&state, root, true).await.unwrap_err();
        assert!(
            err.to_string().contains("failed to read vector row count"),
            "unexpected error: {err}"
        );
        assert!(
            err.to_string().contains("stats backend down"),
            "unexpected error: {err}"
        );
        assert_eq!(state.get_status().await.status, IndexState::Failed);

        embedding.wait().await;
        milvus.wait().await;
    }

    #[tokio::test]
    async fn test_stats_error_still_persists_manifest_for_later_recovery() {
        let temp_dir = TempDir::new().unwrap();
        let root = temp_dir.path();
        let cache_dir = TempDir::new().unwrap();
        let _cache_lock = set_test_cache_dir_async(cache_dir.path()).await;
        fs::write(root.join("a.rs"), "pub fn alpha() -> i32 {\n    1\n}\n").unwrap();

        let milvus_state = Arc::new(Mutex::new(MockMilvusState::default()));
        let milvus = spawn_stateful_mock_milvus_server(milvus_state.clone()).await;
        let embedding = spawn_dynamic_mock_embedding_server().await;
        let state = make_test_indexer_state(root, &embedding.base_url, &milvus.base_url, 4);

        index_codebase(&state, root, false).await.unwrap();
        assert!(state
            .manifest_store
            .load(root)
            .unwrap()
            .unwrap()
            .files
            .iter()
            .all(|file| file.relative_path != "b.rs"));

        fs::write(root.join("b.rs"), "pub fn beta() -> i32 {\n    2\n}\n").unwrap();
        milvus_state.lock().unwrap().stats_error = true;
        let err = update_codebase_index(&state, root).await.unwrap_err();
        assert!(
            err.to_string().contains("stats backend down"),
            "unexpected error: {err}"
        );
        assert_eq!(state.get_status().await.status, IndexState::Failed);

        // The inserted b.rs chunks are already committed, so the manifest must
        // record them even though stats failed after the write.
        let failed_manifest = state.manifest_store.load(root).unwrap().unwrap();
        let b_file = failed_manifest
            .files
            .iter()
            .find(|file| file.relative_path == "b.rs")
            .expect("stats-failed run must persist the applied manifest");
        let b_chunk_ids = b_file.chunk_ids.clone().expect("b.rs chunk ids");
        assert!(!b_chunk_ids.is_empty());

        fs::remove_file(root.join("b.rs")).unwrap();
        milvus_state.lock().unwrap().stats_error = false;
        milvus_state.lock().unwrap().deletes.clear();

        update_codebase_index(&state, root).await.unwrap();
        let recovered_manifest = state.manifest_store.load(root).unwrap().unwrap();
        assert!(recovered_manifest
            .files
            .iter()
            .all(|file| file.relative_path != "b.rs"));
        let expected_deleted = b_chunk_ids
            .iter()
            .map(|chunk_id| milvus_id_for_chunk_id(chunk_id))
            .collect::<BTreeSet<_>>();
        let recorded_deletes = milvus_state.lock().unwrap().deletes.clone();
        let deleted_ids = recorded_deletes
            .iter()
            .flat_map(|request| {
                request
                    .get("ids")
                    .and_then(|ids| ids.as_array())
                    .cloned()
                    .unwrap_or_default()
            })
            .filter_map(|id| id.as_i64())
            .collect::<BTreeSet<_>>();
        assert_eq!(deleted_ids, expected_deleted);
        assert_eq!(state.get_status().await.status, IndexState::Completed);

        embedding.wait().await;
        milvus.wait().await;
    }

    #[tokio::test]
    async fn test_incremental_noop_update_does_not_substitute_stale_vector_count() {
        let temp_dir = TempDir::new().unwrap();
        let root = temp_dir.path();
        let cache_dir = TempDir::new().unwrap();
        let _cache_lock = set_test_cache_dir_async(cache_dir.path()).await;
        fs::write(root.join("main.py"), "def add(a, b):\n    return a + b\n").unwrap();

        let milvus_state = Arc::new(Mutex::new(MockMilvusState::default()));
        let milvus = spawn_stateful_mock_milvus_server(milvus_state.clone()).await;
        let embedding = spawn_dynamic_mock_embedding_server().await;
        let state = make_test_indexer_state(root, &embedding.base_url, &milvus.base_url, 4);

        index_codebase(&state, root, false).await.unwrap();
        // Drop the persisted status so previous_status is the zero default
        // while the manifest still matches the unchanged files.
        fs::remove_file(root.join(".sindexer").join("index-status.json")).unwrap();
        milvus_state.lock().unwrap().stats_error = true;

        let err = update_codebase_index(&state, root).await.unwrap_err();
        assert!(
            err.to_string().contains("failed to read vector row count"),
            "unexpected error: {err}"
        );
        assert!(
            err.to_string().contains("stats backend down"),
            "unexpected error: {err}"
        );
        assert_eq!(state.get_status().await.status, IndexState::Failed);

        embedding.wait().await;
        milvus.wait().await;
    }
}
