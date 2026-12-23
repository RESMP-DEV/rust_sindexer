//! Fleet-wide hybrid search across every active index target.
//!
//! Targets come from `index-targets.json` (`active_primary` plus
//! `non_git_roots`) and honor the exclusions authority in
//! `src/exclusions.rs`: automatic enumeration skips both hard and soft
//! exclusions, while explicit `--include-root` paths pass through
//! `exclusions::check_access` (hard exclusions fail closed, soft exclusions
//! warn and proceed). The query is embedded once and reused for every root.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{anyhow, Context, Result};
use futures::StreamExt;
use serde::{Deserialize, Serialize};
use std::time::Instant;
use tokio::task;

use crate::exclusions::{self, Exclusion};
use crate::lexical::LexicalIndex;
use crate::mcp::hybrid::{filter_hits, hit_key, HybridHit};
use crate::mcp::state::{vector_hit_to_result, SharedState};
use crate::vectordb::collection_name_from_path;

const FLEET_CONCURRENCY: usize = 8;

/// Top-level schema of `index-targets.json` (only the searchable arrays).
#[derive(Debug, Clone, Deserialize)]
pub struct TargetsFile {
    #[serde(default)]
    pub active_primary: Vec<ActivePrimaryTarget>,
    #[serde(default)]
    pub non_git_roots: Vec<NonGitRootTarget>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ActivePrimaryTarget {
    #[serde(default)]
    pub category: String,
    pub name: String,
    pub path: String,
    #[serde(default)]
    pub scope: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct NonGitRootTarget {
    #[serde(default)]
    pub kind: String,
    pub name: String,
    pub path: String,
    #[serde(default)]
    pub collection_hint: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FleetTarget {
    pub name: String,
    pub path: PathBuf,
    pub collection_hint: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ResolvedRoots {
    pub roots: Vec<FleetTarget>,
    /// Targets skipped during resolution (excluded or duplicate paths).
    pub skipped: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct FleetSearchResults {
    pub count: usize,
    pub degraded: bool,
    pub backend_errors: Vec<String>,
    pub roots_searched: usize,
    pub roots_skipped: usize,
    /// Roots skipped because neither backend had an index. `roots_skipped`
    /// additionally counts resolution-time exclusions and duplicates.
    pub roots_skipped_unindexed: usize,
    pub embed_ms: u64,
    pub search_ms: u64,
    pub results: Vec<FleetHit>,
}

#[derive(Debug, Clone, Serialize)]
pub struct FleetHit {
    pub repo: String,
    pub root: PathBuf,
    pub file_path: PathBuf,
    pub relative_path: String,
    pub start_line: u32,
    pub end_line: u32,
    pub language: String,
    pub content: String,
    pub score: f32,
}

/// Structured fail-closed error carrying every backend error recorded during
/// the run together with root counts.
#[derive(Debug, Clone)]
pub struct FleetSearchError {
    pub backend_errors: Vec<String>,
    pub roots_searched: usize,
    pub roots_skipped: usize,
    pub roots_skipped_unindexed: usize,
    pub embed_ms: u64,
    pub search_ms: u64,
}

impl fmt::Display for FleetSearchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "fleet search failed (roots_searched={}, roots_skipped={})",
            self.roots_searched, self.roots_skipped
        )?;
        if self.backend_errors.is_empty() {
            write!(f, ": no fleet roots had an indexed backend")
        } else {
            write!(f, ": {}", self.backend_errors.join("; "))
        }
    }
}

impl std::error::Error for FleetSearchError {}

/// Default `index-targets.json` location under `$HOME`.
pub fn default_targets_file() -> Option<PathBuf> {
    std::env::var_os("HOME").map(|home| {
        PathBuf::from(home)
            .join("agent-grounding")
            .join("grounding")
            .join("index-targets.json")
    })
}

/// Load and parse an explicit targets file or the default one.
pub fn load_targets(targets_file: Option<&Path>) -> Result<TargetsFile> {
    let path = match targets_file {
        Some(path) => path.to_path_buf(),
        None => default_targets_file().ok_or_else(|| {
            anyhow!("HOME is not set; cannot locate agent-grounding/grounding/index-targets.json")
        })?,
    };
    let raw = std::fs::read_to_string(&path)
        .with_context(|| format!("reading fleet targets file {}", path.display()))?;
    serde_json::from_str(&raw)
        .with_context(|| format!("parsing fleet targets file {}", path.display()))
}

/// Resolve the fleet target list from a targets file, skipping excluded
/// targets and deduplicating by normalized path, then append explicit
/// `include_roots` (hard exclusions fail closed, soft exclusions warn).
pub fn resolve_roots(
    targets_file: Option<&Path>,
    include_roots: &[PathBuf],
) -> Result<ResolvedRoots> {
    let loaded = exclusions::load()?;
    let targets = load_targets(targets_file)?;
    resolve_targets(targets, include_roots, &loaded)
}

pub(crate) fn resolve_targets(
    targets: TargetsFile,
    include_roots: &[PathBuf],
    exclusions: &[Exclusion],
) -> Result<ResolvedRoots> {
    let mut roots = Vec::new();
    let mut seen = HashSet::new();
    let mut skipped = 0usize;

    for target in targets.active_primary {
        let candidate = FleetTarget {
            name: target.name,
            path: PathBuf::from(target.path),
            collection_hint: None,
        };
        if !add_automatic_target(candidate, exclusions, &mut roots, &mut seen) {
            skipped += 1;
        }
    }
    for target in targets.non_git_roots {
        let candidate = FleetTarget {
            name: target.name,
            path: PathBuf::from(target.path),
            collection_hint: target.collection_hint,
        };
        if !add_automatic_target(candidate, exclusions, &mut roots, &mut seen) {
            skipped += 1;
        }
    }
    for raw in include_roots {
        let path = std::path::absolute(raw).unwrap_or_else(|_| raw.clone());
        exclusions::check_access_in(exclusions, &path, "search")?;
        let name = path
            .file_name()
            .map(|name| name.to_string_lossy().to_string())
            .unwrap_or_else(|| path.display().to_string());
        let candidate = FleetTarget {
            name,
            path,
            collection_hint: None,
        };
        if !add_unique(candidate, &mut roots, &mut seen) {
            skipped += 1;
        }
    }

    Ok(ResolvedRoots { roots, skipped })
}

fn add_automatic_target(
    target: FleetTarget,
    exclusions: &[Exclusion],
    roots: &mut Vec<FleetTarget>,
    seen: &mut HashSet<PathBuf>,
) -> bool {
    if exclusions::find_in(exclusions, &target.path).is_some() {
        return false;
    }
    add_unique(target, roots, seen)
}

fn add_unique(
    target: FleetTarget,
    roots: &mut Vec<FleetTarget>,
    seen: &mut HashSet<PathBuf>,
) -> bool {
    let key = exclusions::normalize(&target.path);
    if seen.insert(key) {
        roots.push(target);
        true
    } else {
        false
    }
}

enum RootBackend {
    Indexed(Vec<HybridHit>),
    Unindexed,
    /// Embedder is disabled or failed; the global error already records it.
    Unavailable,
    Failed(String),
}

struct RootSearch {
    target: FleetTarget,
    vector: RootBackend,
    lexical: RootBackend,
}

struct ScopedHit {
    repo: String,
    root: PathBuf,
    collection: String,
    hit: HybridHit,
}

/// Single-call fleet hybrid search: embed the query once, query every resolved
/// root's Milvus collection and Tantivy index concurrently, fuse with
/// root-scoped RRF, and fail closed unless `allow_degraded` is set.
pub async fn search(
    state: &SharedState,
    query: &str,
    limit: usize,
    extensions: &[String],
    targets_file: Option<&Path>,
    include_roots: &[PathBuf],
    allow_degraded: bool,
) -> Result<FleetSearchResults> {
    if limit == 0 {
        return Err(anyhow!("limit must be greater than 0"));
    }

    let ResolvedRoots {
        roots,
        skipped: resolve_skipped,
    } = resolve_roots(targets_file, include_roots)?;
    let mut backend_errors: Vec<String> = Vec::new();

    let embed_started = Instant::now();
    let query_vector = if state.embedder.is_enabled() {
        match state.embedder.embed_query(query).await {
            Ok(vector) => Some(Arc::new(vector.vector)),
            Err(err) => {
                backend_errors.push(format!("embedding backend failed: {err}"));
                None
            }
        }
    } else {
        backend_errors.push(
            "embedding backend disabled: set EMBEDDING_URL to enable semantic search".to_string(),
        );
        None
    };
    let embed_ms = embed_started.elapsed().as_millis() as u64;

    let query: Arc<str> = Arc::from(query);
    let per_root_limit = limit;
    let search_started = Instant::now();
    let completed: Vec<RootSearch> = futures::stream::iter(roots.into_iter().map(|target| {
        search_root(
            state.clone(),
            target,
            query.clone(),
            query_vector.clone(),
            per_root_limit,
        )
    }))
    .buffered(FLEET_CONCURRENCY)
    .collect()
    .await;

    let mut roots_searched = 0usize;
    let mut roots_skipped = resolve_skipped;
    let mut roots_skipped_unindexed = 0usize;
    let mut survivors: Vec<RootSearch> = Vec::with_capacity(completed.len());
    for root_search in completed {
        if let RootBackend::Failed(message) = &root_search.vector {
            backend_errors.push(format!(
                "{} ({}): {message}",
                root_search.target.name,
                root_search.target.path.display()
            ));
        }
        if let RootBackend::Failed(message) = &root_search.lexical {
            backend_errors.push(format!(
                "{} ({}): {message}",
                root_search.target.name,
                root_search.target.path.display()
            ));
        }
        let has_indexed = matches!(root_search.vector, RootBackend::Indexed(_))
            || matches!(root_search.lexical, RootBackend::Indexed(_));
        if has_indexed {
            roots_searched += 1;
            survivors.push(root_search);
        } else {
            roots_skipped += 1;
            let has_failed = matches!(root_search.vector, RootBackend::Failed(_))
                || matches!(root_search.lexical, RootBackend::Failed(_));
            if !has_failed {
                roots_skipped_unindexed += 1;
            }
        }
    }

    if roots_searched == 0 {
        let mut errors = backend_errors;
        if errors.is_empty() {
            errors.push("no fleet roots had an indexed backend".to_string());
        }
        return Err(FleetSearchError {
            backend_errors: errors,
            roots_searched,
            roots_skipped,
            roots_skipped_unindexed,
            embed_ms,
            search_ms: search_started.elapsed().as_millis() as u64,
        }
        .into());
    }
    if !backend_errors.is_empty() && !allow_degraded {
        return Err(FleetSearchError {
            backend_errors,
            roots_searched,
            roots_skipped,
            roots_skipped_unindexed,
            embed_ms,
            search_ms: search_started.elapsed().as_millis() as u64,
        }
        .into());
    }

    let degraded = !backend_errors.is_empty();
    let results = fuse_fleet_hits(survivors, extensions, limit);
    let search_ms = search_started.elapsed().as_millis() as u64;
    Ok(FleetSearchResults {
        count: results.len(),
        degraded,
        backend_errors,
        roots_searched,
        roots_skipped,
        roots_skipped_unindexed,
        embed_ms,
        search_ms,
        results,
    })
}

/// Measure a fused fleet hit list: excerpt volume returned versus the
/// on-disk size of the unique files the hits point at (fleet hits carry
/// absolute resolved paths). File sizes are best-effort — missing files
/// contribute zero.
pub fn measure_fleet_hits(hits: &[FleetHit]) -> crate::usage::HitMetrics {
    let mut files: HashSet<&Path> = HashSet::new();
    let mut excerpt_chars = 0usize;
    let mut hit_file_bytes = 0u64;
    let mut top_hit_file_bytes = 0u64;
    for (index, hit) in hits.iter().enumerate() {
        excerpt_chars += hit.content.chars().count();
        let size = std::fs::metadata(&hit.file_path)
            .map(|metadata| metadata.len())
            .unwrap_or(0);
        if index == 0 {
            top_hit_file_bytes = size;
        }
        if files.insert(hit.file_path.as_path()) {
            hit_file_bytes += size;
        }
    }
    crate::usage::HitMetrics {
        results: hits.len(),
        excerpt_chars,
        hit_files: files.len(),
        hit_file_bytes,
        top_hit_file_bytes,
    }
}

async fn search_root(
    state: SharedState,
    target: FleetTarget,
    query: Arc<str>,
    vector: Option<Arc<Vec<f32>>>,
    per_root_limit: usize,
) -> RootSearch {
    let collection = collection_for_target(&target);
    let vector_task = async {
        let Some(vector) = vector else {
            return RootBackend::Unavailable;
        };
        match state.vector_store.has_collection(&collection).await {
            Ok(false) => RootBackend::Unindexed,
            Ok(true) => match state
                .vector_store
                .search(&collection, &vector, per_root_limit)
                .await
            {
                Ok(hits) => RootBackend::Indexed(
                    hits.into_iter()
                        .map(|hit| {
                            let result = vector_hit_to_result(hit);
                            HybridHit {
                                chunk: result.chunk,
                                score: result.score,
                            }
                        })
                        .collect(),
                ),
                Err(err) => RootBackend::Failed(format!(
                    "vector search failed for collection {collection}: {err}"
                )),
            },
            Err(err) => RootBackend::Failed(format!(
                "vector has_collection failed for collection {collection}: {err}"
            )),
        }
    };
    let lexical_task = async {
        let path = target.path.clone();
        let query = query.clone();
        match task::spawn_blocking(move || -> Result<RootBackend> {
            if !LexicalIndex::exists(&path)? {
                return Ok(RootBackend::Unindexed);
            }
            let index = LexicalIndex::open(&path)?;
            let mut hits = index.search(query.as_ref(), per_root_limit)?;
            for hit in &mut hits {
                if hit.chunk.file_path.as_os_str().is_empty() {
                    hit.chunk.file_path = path.join(&hit.chunk.relative_path);
                }
            }
            Ok(RootBackend::Indexed(hits))
        })
        .await
        {
            Ok(Ok(backend)) => backend,
            Ok(Err(err)) => RootBackend::Failed(format!("lexical search failed: {err}")),
            Err(err) => RootBackend::Failed(format!("failed to join lexical search task: {err}")),
        }
    };

    let (vector, lexical) = tokio::join!(vector_task, lexical_task);
    RootSearch {
        target,
        vector,
        lexical,
    }
}

/// Resolve the collection a target is indexed under: an explicit
/// `collection_hint` from the targets file wins over path-derived identity.
fn collection_for_target(target: &FleetTarget) -> String {
    target
        .collection_hint
        .as_deref()
        .map(str::trim)
        .filter(|hint| !hint.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| collection_name_from_path(&target.path))
}

fn fuse_fleet_hits(roots: Vec<RootSearch>, extensions: &[String], limit: usize) -> Vec<FleetHit> {
    let mut fused: HashMap<String, ScopedHit> = HashMap::new();
    for root in roots {
        let RootSearch {
            target,
            vector,
            lexical,
        } = root;
        let collection = collection_for_target(&target);
        // Rank each backend within its root so an earlier root's hit count
        // cannot renumber a later root's backend ranks.
        if let RootBackend::Indexed(hits) = vector {
            merge_scoped_hits(
                &mut fused,
                scope_hits(&target, &collection, filter_hits(hits, extensions)),
            );
        }
        if let RootBackend::Indexed(hits) = lexical {
            merge_scoped_hits(
                &mut fused,
                scope_hits(&target, &collection, filter_hits(hits, extensions)),
            );
        }
    }

    let mut fused: Vec<ScopedHit> = fused.into_values().collect();
    fused.sort_by(|left, right| {
        right
            .hit
            .score
            .total_cmp(&left.hit.score)
            .then_with(|| left.repo.cmp(&right.repo))
            .then_with(|| left.root.cmp(&right.root))
            .then_with(|| {
                left.hit
                    .chunk
                    .relative_path
                    .cmp(&right.hit.chunk.relative_path)
            })
            .then_with(|| left.hit.chunk.start_line.cmp(&right.hit.chunk.start_line))
            .then_with(|| left.hit.chunk.end_line.cmp(&right.hit.chunk.end_line))
            .then_with(|| left.hit.chunk.id.cmp(&right.hit.chunk.id))
    });
    fused.truncate(limit);
    fused.into_iter().map(scoped_into_fleet_hit).collect()
}

fn scope_hits(target: &FleetTarget, collection: &str, hits: Vec<HybridHit>) -> Vec<ScopedHit> {
    hits.into_iter()
        .map(|hit| ScopedHit {
            repo: target.name.clone(),
            root: target.path.clone(),
            collection: collection.to_string(),
            hit,
        })
        .collect()
}

fn merge_scoped_hits(fused: &mut HashMap<String, ScopedHit>, hits: Vec<ScopedHit>) {
    for (rank, scoped) in hits.into_iter().enumerate() {
        let scope = format!(
            "{}\u{0}{}",
            exclusions::normalize(&scoped.root).display(),
            scoped.collection
        );
        let key = format!("{scope}\u{0}{}", hit_key(&scoped.hit.chunk));
        let rrf_score = 1.0 / (60.0 + rank as f32 + 1.0);
        fused
            .entry(key)
            .and_modify(|existing| {
                existing.hit.score += rrf_score;
                if existing.hit.chunk.file_path.as_os_str().is_empty()
                    && !scoped.hit.chunk.file_path.as_os_str().is_empty()
                {
                    existing.hit.chunk.file_path = scoped.hit.chunk.file_path.clone();
                }
            })
            .or_insert(ScopedHit {
                repo: scoped.repo,
                root: scoped.root,
                collection: scoped.collection,
                hit: HybridHit {
                    chunk: scoped.hit.chunk,
                    score: rrf_score,
                },
            });
    }
}

fn scoped_into_fleet_hit(scoped: ScopedHit) -> FleetHit {
    let mut file_path = scoped.hit.chunk.file_path;
    if file_path.as_os_str().is_empty() {
        file_path = scoped.root.join(&scoped.hit.chunk.relative_path);
    }
    FleetHit {
        repo: scoped.repo,
        root: scoped.root,
        file_path,
        relative_path: scoped.hit.chunk.relative_path,
        start_line: scoped.hit.chunk.start_line,
        end_line: scoped.hit.chunk.end_line,
        language: scoped.hit.chunk.language,
        content: scoped.hit.chunk.content,
        score: scoped.hit.score,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mcp::hybrid::HybridHit;
    use crate::types::CodeChunk;
    use tempfile::tempdir;

    fn target(name: &str, path: &Path) -> FleetTarget {
        FleetTarget {
            name: name.to_string(),
            path: path.to_path_buf(),
            collection_hint: None,
        }
    }

    fn active(name: &str, path: &Path) -> ActivePrimaryTarget {
        ActivePrimaryTarget {
            category: "test".to_string(),
            name: name.to_string(),
            path: path.to_string_lossy().to_string(),
            scope: "active".to_string(),
        }
    }

    fn non_git(name: &str, path: &Path) -> NonGitRootTarget {
        NonGitRootTarget {
            kind: "non-git-root".to_string(),
            name: name.to_string(),
            path: path.to_string_lossy().to_string(),
            collection_hint: Some("sindexer".to_string()),
        }
    }

    #[test]
    fn load_targets_parses_active_and_non_git_roots() {
        let dir = tempdir().unwrap();
        let file = dir.path().join("targets.json");
        std::fs::write(
            &file,
            serde_json::json!({
                "active_primary": [{
                    "category": "own-org",
                    "name": "repo-a",
                    "path": "/tmp/repo-a",
                    "scope": "active"
                }],
                "non_git_roots": [{
                    "kind": "non-git-root",
                    "name": "memory-sync",
                    "path": "/tmp/memory-sync",
                    "collection_hint": "sindexer"
                }]
            })
            .to_string(),
        )
        .unwrap();

        let targets = load_targets(Some(&file)).unwrap();
        assert_eq!(targets.active_primary.len(), 1);
        assert_eq!(targets.active_primary[0].name, "repo-a");
        assert_eq!(targets.non_git_roots.len(), 1);
        assert_eq!(targets.non_git_roots[0].name, "memory-sync");
        assert_eq!(
            targets.non_git_roots[0].collection_hint.as_deref(),
            Some("sindexer")
        );
    }

    #[test]
    fn resolve_targets_skips_exclusions_dedupes_and_checks_includes() {
        let dir = tempdir().unwrap();
        let repo_a = dir.path().join("repo-a");
        let repo_b = dir.path().join("repo-b");
        let hard = dir.path().join("hard");
        let soft = dir.path().join("soft");
        let extra = dir.path().join("extra");
        for path in [&repo_a, &repo_b, &hard, &soft, &extra] {
            std::fs::create_dir_all(path).unwrap();
        }
        let exclusions_file = dir.path().join("exclusions.json");
        std::fs::write(
            &exclusions_file,
            serde_json::json!({
                "exclusions": [
                    {
                        "path": hard.to_string_lossy(),
                        "name": "hard",
                        "mode": "hard",
                        "reason": "test hard lane"
                    },
                    {
                        "path": soft.to_string_lossy(),
                        "name": "soft",
                        "mode": "soft",
                        "reason": "test soft target"
                    }
                ]
            })
            .to_string(),
        )
        .unwrap();
        let exclusions = crate::exclusions::load_from(&exclusions_file).unwrap();
        let targets = TargetsFile {
            active_primary: vec![
                active("repo-a", &repo_a),
                active("repo-a-duplicate", &repo_a),
                active("hard", &hard),
                active("soft", &soft),
            ],
            non_git_roots: vec![non_git("repo-b", &repo_b)],
        };

        let resolved = resolve_targets(targets.clone(), &[], &exclusions).unwrap();
        assert_eq!(
            resolved
                .roots
                .iter()
                .map(|root| root.name.as_str())
                .collect::<Vec<_>>(),
            vec!["repo-a", "repo-b"]
        );
        // One duplicate plus one hard and one soft automatic target.
        assert_eq!(resolved.skipped, 3);

        let err =
            resolve_targets(targets.clone(), std::slice::from_ref(&hard), &exclusions).unwrap_err();
        assert!(err.to_string().contains("hard-excluded"));

        let resolved =
            resolve_targets(targets, &[soft.clone(), extra.clone()], &exclusions).unwrap();
        assert_eq!(
            resolved
                .roots
                .iter()
                .map(|root| root.name.as_str())
                .collect::<Vec<_>>(),
            vec!["repo-a", "repo-b", "soft", "extra"]
        );
    }

    #[test]
    fn resolve_targets_preserves_collection_hint() {
        let dir = tempdir().unwrap();
        let repo = dir.path().join("repo");
        std::fs::create_dir_all(&repo).unwrap();
        let non_git_repo = dir.path().join("non-git-repo");
        std::fs::create_dir_all(&non_git_repo).unwrap();
        let targets = TargetsFile {
            active_primary: vec![active("active-repo", &repo)],
            non_git_roots: vec![non_git("non-git-repo", &non_git_repo)],
        };
        let resolved = resolve_targets(targets, &[], &[]).unwrap();
        assert_eq!(resolved.roots.len(), 2);
        assert_eq!(resolved.roots[0].collection_hint, None);
        assert_eq!(
            resolved.roots[1].collection_hint.as_deref(),
            Some("sindexer")
        );
        assert_eq!(collection_for_target(&resolved.roots[1]), "sindexer");
        assert_ne!(
            collection_for_target(&resolved.roots[0]),
            "sindexer",
            "targets without a hint must derive the collection from the path"
        );
    }

    #[test]
    fn fusion_preserves_backend_ranks_and_is_order_independent() {
        let dir = tempdir().unwrap();
        let repo_a = dir.path().join("repo-a");
        let repo_b = dir.path().join("repo-b");
        let chunk = |id: &str| CodeChunk {
            id: id.to_string(),
            content: "pub fn shared() {}".to_string(),
            file_path: PathBuf::new(),
            relative_path: "src/lib.rs".to_string(),
            start_line: 1,
            end_line: 1,
            language: "rust".to_string(),
        };
        let root_search = |name: &str, path: &Path, chunk: CodeChunk| RootSearch {
            target: target(name, path),
            vector: RootBackend::Indexed(vec![HybridHit {
                chunk: chunk.clone(),
                score: 0.9,
            }]),
            lexical: RootBackend::Indexed(vec![HybridHit { chunk, score: 0.8 }]),
        };

        let fused_forward = fuse_fleet_hits(
            vec![
                root_search("repo-a", &repo_a, chunk("a")),
                root_search("repo-b", &repo_b, chunk("b")),
            ],
            &[],
            10,
        );
        let fused_reverse = fuse_fleet_hits(
            vec![
                root_search("repo-b", &repo_b, chunk("b")),
                root_search("repo-a", &repo_a, chunk("a")),
            ],
            &[],
            10,
        );

        // One hit per backend per root means every hit earns exactly the
        // rank-1 RRF contribution from both backends.
        let expected = 2.0 / 61.0;
        for fused in [&fused_forward, &fused_reverse] {
            assert_eq!(fused.len(), 2);
            assert!(fused.iter().all(|hit| hit.score == expected));
        }
        // Equal scores must resolve to the same winner regardless of the
        // targets-file ordering used to reach the fusion stage.
        assert_eq!(fused_forward[0].repo, fused_reverse[0].repo);
        assert_eq!(
            fused_forward[0].relative_path,
            fused_reverse[0].relative_path
        );
    }

    #[test]
    fn fusion_keeps_identical_hits_from_different_roots_separate() {
        let dir = tempdir().unwrap();
        let repo_a = dir.path().join("repo-a");
        let repo_b = dir.path().join("repo-b");
        let chunk = CodeChunk {
            id: "src/lib.rs:fallback:identical".to_string(),
            content: "pub fn shared() {}".to_string(),
            file_path: PathBuf::new(),
            relative_path: "src/lib.rs".to_string(),
            start_line: 1,
            end_line: 1,
            language: "rust".to_string(),
        };
        let hit = HybridHit { chunk, score: 0.9 };
        let roots = vec![
            RootSearch {
                target: target("repo-a", &repo_a),
                vector: RootBackend::Indexed(vec![hit.clone()]),
                lexical: RootBackend::Unindexed,
            },
            RootSearch {
                target: target("repo-b", &repo_b),
                vector: RootBackend::Indexed(vec![hit]),
                lexical: RootBackend::Unindexed,
            },
        ];

        let fused = fuse_fleet_hits(roots, &[], 10);
        assert_eq!(fused.len(), 2);
        let repos = fused
            .iter()
            .map(|hit| hit.repo.as_str())
            .collect::<std::collections::HashSet<_>>();
        assert_eq!(repos, std::collections::HashSet::from(["repo-a", "repo-b"]));
        assert!(fused.iter().all(|hit| hit.root != PathBuf::new()));
        assert!(fused
            .iter()
            .all(|hit| hit.file_path == hit.root.join("src/lib.rs")));
    }
}
