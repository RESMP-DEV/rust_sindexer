use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tracing::{debug, info};

use crate::splitter;
use crate::types::IndexStatus;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct IndexInputs {
    pub chunk_size: usize,
    pub overlap_lines: usize,
    pub min_chunk_lines: u32,
    pub target_chunk_lines: u32,
    pub extensions: Vec<String>,
    pub ignore_patterns: Vec<String>,
    #[serde(default = "default_max_file_size")]
    pub max_file_size: u64,
    #[serde(default)]
    pub follow_symlinks: bool,
    #[serde(default)]
    pub embedding_passage_prefix_sha256: String,
    #[serde(default)]
    pub embedding_dimension: usize,
    /// Chunk identity scheme. Zero is the implicit value in legacy manifests;
    /// version 2 derives fallback IDs from content as well as position.
    #[serde(default)]
    pub chunk_identity_version: u16,
}

fn default_max_file_size() -> u64 {
    1024 * 1024
}

impl IndexInputs {
    pub fn from_splitter_and_walker(
        splitter: &splitter::Config,
        extensions: &[String],
        ignore_patterns: &[String],
        max_file_size: u64,
        follow_symlinks: bool,
        embedding_passage_prefix: &str,
        embedding_dimension: usize,
    ) -> Self {
        Self {
            chunk_size: splitter.max_chunk_bytes,
            overlap_lines: splitter.overlap_lines,
            min_chunk_lines: splitter.min_chunk_lines,
            target_chunk_lines: splitter.target_chunk_lines,
            extensions: extensions.to_vec(),
            ignore_patterns: ignore_patterns.to_vec(),
            max_file_size,
            follow_symlinks,
            embedding_passage_prefix_sha256: if embedding_passage_prefix.is_empty() {
                String::new()
            } else {
                format!("{:x}", Sha256::digest(embedding_passage_prefix.as_bytes()))
            },
            embedding_dimension,
            chunk_identity_version: 2,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FileFingerprint {
    pub relative_path: String,
    pub sha256: String,
    /// Chunk IDs produced by the previous run for this file.
    ///
    /// Absent in manifests written before targeted deletes existed. Callers
    /// must treat absence as "unknown", not an empty set, and fall back to a
    /// whole-file delete so chunks for a modified file cannot be orphaned.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chunk_ids: Option<Vec<String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct IndexManifest {
    pub collection_name: String,
    pub inputs: IndexInputs,
    pub files: Vec<FileFingerprint>,
}

impl IndexManifest {
    pub fn matches_index_inputs(&self, collection_name: &str, inputs: &IndexInputs) -> bool {
        self.collection_name == collection_name && self.inputs == *inputs
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManifestDiff {
    pub added: Vec<String>,
    pub modified: Vec<String>,
    pub deleted: Vec<String>,
}

impl ManifestDiff {
    pub fn is_empty(&self) -> bool {
        self.added.is_empty() && self.modified.is_empty() && self.deleted.is_empty()
    }
}

#[derive(Debug, Clone, Default)]
pub struct ManifestStore;

impl ManifestStore {
    pub fn load(&self, path: &Path) -> Result<Option<IndexManifest>> {
        let manifest_path = manifest_path(path);
        if !manifest_path.exists() {
            debug!(path = %path.display(), "no manifest found");
            return Ok(None);
        }

        debug!(path = %manifest_path.display(), "loading index manifest");
        let contents = fs::read_to_string(&manifest_path)
            .with_context(|| format!("failed to read manifest {}", manifest_path.display()))?;
        let manifest = serde_json::from_str(&contents)
            .with_context(|| format!("failed to parse manifest {}", manifest_path.display()))?;
        Ok(Some(manifest))
    }

    pub fn write_for_files(
        &self,
        path: &Path,
        collection_name: &str,
        inputs: &IndexInputs,
        files: &[PathBuf],
    ) -> Result<()> {
        let fingerprints = fingerprint_files(path, files)?;
        self.write_with_fingerprints(path, collection_name, inputs, fingerprints)
    }

    pub fn write_for_files_with_chunk_ids(
        &self,
        path: &Path,
        collection_name: &str,
        inputs: &IndexInputs,
        files: &[PathBuf],
        chunk_ids_by_path: &BTreeMap<String, Vec<String>>,
    ) -> Result<()> {
        let fingerprints = fingerprint_files_with_chunks(path, files, chunk_ids_by_path)?;
        self.write_with_fingerprints(path, collection_name, inputs, fingerprints)
    }

    pub fn write_with_fingerprints(
        &self,
        path: &Path,
        collection_name: &str,
        inputs: &IndexInputs,
        fingerprints: Vec<FileFingerprint>,
    ) -> Result<()> {
        let manifest_path = manifest_path(path);
        if let Some(parent) = manifest_path.parent() {
            fs::create_dir_all(parent).with_context(|| {
                format!("failed to create manifest directory {}", parent.display())
            })?;
        }

        let file_count = fingerprints.len();
        let manifest = IndexManifest {
            collection_name: collection_name.to_string(),
            inputs: inputs.clone(),
            files: fingerprints,
        };

        let json =
            serde_json::to_string_pretty(&manifest).context("failed to serialize manifest")?;
        fs::write(&manifest_path, json)
            .with_context(|| format!("failed to write manifest {}", manifest_path.display()))?;
        info!(path = %manifest_path.display(), files = file_count, "index manifest written");
        Ok(())
    }

    pub fn load_status(&self, path: &Path) -> Result<Option<IndexStatus>> {
        let status_path = status_path(path);
        if !status_path.exists() {
            return Ok(None);
        }

        let contents = fs::read_to_string(&status_path)
            .with_context(|| format!("failed to read status {}", status_path.display()))?;
        let status = serde_json::from_str(&contents)
            .with_context(|| format!("failed to parse status {}", status_path.display()))?;
        Ok(Some(status))
    }

    pub fn write_status(&self, path: &Path, status: &IndexStatus) -> Result<()> {
        let status_path = status_path(path);
        if let Some(parent) = status_path.parent() {
            fs::create_dir_all(parent).with_context(|| {
                format!("failed to create status directory {}", parent.display())
            })?;
        }

        let json =
            serde_json::to_string_pretty(status).context("failed to serialize index status")?;
        static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);
        let temp_path = status_path.with_extension(format!(
            "json.tmp.{}.{}",
            process::id(),
            TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        fs::write(&temp_path, json)
            .with_context(|| format!("failed to write status {}", temp_path.display()))?;
        fs::rename(&temp_path, &status_path).with_context(|| {
            format!(
                "failed to replace status {} with {}",
                temp_path.display(),
                status_path.display()
            )
        })?;
        Ok(())
    }

    pub fn clear_status(&self, path: &Path) -> Result<()> {
        let status_path = status_path(path);
        if !status_path.exists() {
            return Ok(());
        }

        fs::remove_file(&status_path)
            .with_context(|| format!("failed to remove status {}", status_path.display()))?;
        Ok(())
    }
}

pub fn diff_manifest_against_files(
    previous: &IndexManifest,
    path: &Path,
    _collection_name: &str,
    _inputs: &IndexInputs,
    files: &[PathBuf],
) -> Result<(ManifestDiff, Vec<FileFingerprint>)> {
    let current_fingerprints = fingerprint_files(path, files)?;

    let previous_map: BTreeMap<_, _> = previous
        .files
        .iter()
        .map(|file| (file.relative_path.clone(), file.sha256.clone()))
        .collect();
    let current_map: BTreeMap<_, _> = current_fingerprints
        .iter()
        .map(|file| (file.relative_path.clone(), file.sha256.clone()))
        .collect();

    let previous_paths: BTreeSet<_> = previous_map.keys().cloned().collect();
    let current_paths: BTreeSet<_> = current_map.keys().cloned().collect();

    let added = current_paths
        .difference(&previous_paths)
        .cloned()
        .collect::<Vec<_>>();
    let deleted = previous_paths
        .difference(&current_paths)
        .cloned()
        .collect::<Vec<_>>();
    let modified = current_paths
        .intersection(&previous_paths)
        .filter(|path| previous_map.get(*path) != current_map.get(*path))
        .cloned()
        .collect::<Vec<_>>();

    let diff = ManifestDiff {
        added,
        modified,
        deleted,
    };
    info!(
        added = diff.added.len(),
        modified = diff.modified.len(),
        deleted = diff.deleted.len(),
        "manifest diff computed"
    );
    Ok((diff, current_fingerprints))
}

pub fn fingerprint_files(root: &Path, files: &[PathBuf]) -> Result<Vec<FileFingerprint>> {
    fingerprint_files_with_chunks(root, files, &BTreeMap::new())
}

/// Fingerprint files and attach the chunk IDs each file currently produces.
///
/// Chunk IDs let the next incremental run delete only the chunks that truly
/// disappeared, instead of tombstoning every vector of a modified file before
/// rewriting it.
pub fn fingerprint_files_with_chunks(
    root: &Path,
    files: &[PathBuf],
    chunk_ids_by_path: &BTreeMap<String, Vec<String>>,
) -> Result<Vec<FileFingerprint>> {
    debug!(root = %root.display(), file_count = files.len(), "fingerprinting files");
    let results: Vec<Result<FileFingerprint>> = files
        .par_iter()
        .map(|path| -> Result<FileFingerprint> {
            let contents = fs::read(path)
                .with_context(|| format!("failed to read file for manifest {}", path.display()))?;
            let relative_path = path
                .strip_prefix(root)
                .unwrap_or(path)
                .to_string_lossy()
                .to_string();
            let mut hasher = Sha256::new();
            hasher.update(&contents);
            Ok(FileFingerprint {
                relative_path: relative_path.clone(),
                sha256: hex::encode(hasher.finalize()),
                chunk_ids: chunk_ids_by_path.get(&relative_path).cloned(),
            })
        })
        .collect();

    let mut fingerprints = results.into_iter().collect::<Result<Vec<_>>>()?;
    fingerprints.sort_unstable_by(|a, b| a.relative_path.cmp(&b.relative_path));
    Ok(fingerprints)
}

fn manifest_path(root: &Path) -> PathBuf {
    root.join(".sindexer").join("index-manifest.json")
}

fn status_path(root: &Path) -> PathBuf {
    root.join(".sindexer").join("index-status.json")
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn legacy_manifests_without_chunk_ids_deserialize() {
        let legacy = r#"{
            "collection_name": "collection",
            "inputs": {
                "chunk_size": 512,
                "overlap_lines": 3,
                "min_chunk_lines": 5,
                "target_chunk_lines": 50,
                "extensions": ["rs"],
                "ignore_patterns": [],
                "embedding_passage_prefix_sha256": "",
                "embedding_dimension": 384
            },
            "files": [{"relative_path": "src/keep.rs", "sha256": "abc"}]
        }"#;
        let manifest: IndexManifest = serde_json::from_str(legacy).unwrap();
        assert_eq!(manifest.files[0].chunk_ids, None);
        assert_eq!(manifest.inputs.chunk_identity_version, 0);
        let current_inputs = IndexInputs {
            chunk_identity_version: 2,
            ..manifest.inputs.clone()
        };
        assert!(!manifest.matches_index_inputs("collection", &current_inputs));
    }

    #[test]
    fn fingerprinting_attaches_chunk_ids_only_for_indexed_files() {
        let temp = tempdir().unwrap();
        let root = temp.path();
        let src = root.join("src");
        fs::create_dir_all(&src).unwrap();
        fs::write(src.join("indexed.rs"), "fn indexed() {}\n").unwrap();
        fs::write(src.join("untouched.rs"), "fn untouched() {}\n").unwrap();

        let chunk_ids = BTreeMap::from([(
            "src/indexed.rs".to_string(),
            vec!["chunk-a".to_string(), "chunk-b".to_string()],
        )]);
        let files = vec![src.join("indexed.rs"), src.join("untouched.rs")];
        let fingerprints = fingerprint_files_with_chunks(root, &files, &chunk_ids).unwrap();

        let indexed = fingerprints
            .iter()
            .find(|fp| fp.relative_path == "src/indexed.rs")
            .unwrap();
        assert_eq!(
            indexed.chunk_ids.as_deref(),
            Some(["chunk-a".to_string(), "chunk-b".to_string()].as_slice())
        );
        let untouched = fingerprints
            .iter()
            .find(|fp| fp.relative_path == "src/untouched.rs")
            .unwrap();
        assert_eq!(untouched.chunk_ids, None);
    }

    #[test]
    fn diff_reports_added_modified_and_deleted_files() {
        let temp = tempdir().unwrap();
        let root = temp.path();
        let src = root.join("src");
        fs::create_dir_all(&src).unwrap();
        fs::write(src.join("keep.rs"), "fn keep() {}\n").unwrap();
        fs::write(src.join("new.rs"), "fn new_file() {}\n").unwrap();

        let inputs = IndexInputs {
            chunk_size: 512,
            overlap_lines: 3,
            min_chunk_lines: 5,
            target_chunk_lines: 50,
            extensions: vec!["rs".into()],
            ignore_patterns: vec!["target".into()],
            max_file_size: 1024 * 1024,
            follow_symlinks: false,
            embedding_passage_prefix_sha256: String::new(),
            embedding_dimension: 384,
            chunk_identity_version: 2,
        };

        let previous = IndexManifest {
            collection_name: "collection".into(),
            inputs: inputs.clone(),
            files: vec![
                FileFingerprint {
                    relative_path: "src/keep.rs".into(),
                    sha256: "old".into(),
                    chunk_ids: None,
                },
                FileFingerprint {
                    relative_path: "src/deleted.rs".into(),
                    sha256: "gone".into(),
                    chunk_ids: None,
                },
            ],
        };

        let files = vec![src.join("keep.rs"), src.join("new.rs")];
        let (diff, _fingerprints) =
            diff_manifest_against_files(&previous, root, "collection", &inputs, &files).unwrap();

        assert_eq!(diff.added, vec!["src/new.rs"]);
        assert_eq!(diff.deleted, vec!["src/deleted.rs"]);
        assert_eq!(diff.modified, vec!["src/keep.rs"]);
    }

    #[test]
    fn manifest_store_round_trips_and_matches_inputs() {
        let temp = tempdir().unwrap();
        let root = temp.path();
        let src = root.join("src");
        fs::create_dir_all(&src).unwrap();
        fs::write(src.join("lib.rs"), "fn main() {}\n").unwrap();

        let inputs = IndexInputs {
            chunk_size: 1024,
            overlap_lines: 2,
            min_chunk_lines: 5,
            target_chunk_lines: 40,
            extensions: vec!["rs".into()],
            ignore_patterns: vec!["target".into()],
            max_file_size: 1024 * 1024,
            follow_symlinks: false,
            embedding_passage_prefix_sha256: String::new(),
            embedding_dimension: 384,
            chunk_identity_version: 2,
        };
        let store = ManifestStore;
        let files = vec![src.join("lib.rs")];

        store
            .write_for_files(root, "collection", &inputs, &files)
            .unwrap();
        let manifest = store.load(root).unwrap().unwrap();

        assert!(manifest.matches_index_inputs("collection", &inputs));
        assert!(!manifest.matches_index_inputs("other", &inputs));
        assert_eq!(manifest.files.len(), 1);
        assert_eq!(manifest.files[0].relative_path, "src/lib.rs");
    }

    #[test]
    fn legacy_manifest_defaults_match_historical_walker_inputs() {
        let manifest: IndexManifest = serde_json::from_value(serde_json::json!({
            "collection_name": "collection",
            "inputs": {
                "chunk_size": 512,
                "overlap_lines": 3,
                "min_chunk_lines": 5,
                "target_chunk_lines": 50,
                "extensions": ["rs"],
                "ignore_patterns": ["target"]
            },
            "files": []
        }))
        .unwrap();

        assert_eq!(manifest.inputs.max_file_size, 1024 * 1024);
        assert!(!manifest.inputs.follow_symlinks);
        assert_eq!(manifest.inputs.embedding_passage_prefix_sha256, "");
    }

    #[test]
    fn passage_prefix_changes_manifest_compatibility() {
        let splitter = splitter::Config::default();
        let extensions = vec!["rs".to_string()];
        let ignore_patterns = vec!["target".to_string()];
        let first = IndexInputs::from_splitter_and_walker(
            &splitter,
            &extensions,
            &ignore_patterns,
            1024 * 1024,
            false,
            "passage-a:\n",
            384,
        );
        let second = IndexInputs::from_splitter_and_walker(
            &splitter,
            &extensions,
            &ignore_patterns,
            1024 * 1024,
            false,
            "passage-b:\n",
            384,
        );

        assert_ne!(first.embedding_passage_prefix_sha256, "");
        assert_ne!(first, second);
    }

    #[test]
    fn status_store_round_trips() {
        let temp = tempdir().unwrap();
        let root = temp.path();
        let store = ManifestStore;
        let status = IndexStatus {
            total_files: 10,
            processed_files: 4,
            total_chunks: 12,
            embeddings_generated: 6,
            vectors_inserted: 5,
            status: crate::types::IndexState::Indexing,
        };

        store.write_status(root, &status).unwrap();
        let loaded = store.load_status(root).unwrap().unwrap();

        assert_eq!(loaded.total_files, 10);
        assert_eq!(loaded.processed_files, 4);
        assert_eq!(loaded.total_chunks, 12);
        assert_eq!(loaded.embeddings_generated, 6);
        assert_eq!(loaded.vectors_inserted, 5);
        assert_eq!(loaded.status, crate::types::IndexState::Indexing);

        store.clear_status(root).unwrap();
        assert!(store.load_status(root).unwrap().is_none());
    }

    #[test]
    fn concurrent_status_writes_are_atomic() {
        let temp = tempdir().unwrap();
        let root = temp.path().to_path_buf();
        let reader_root = root.clone();
        let reader = std::thread::spawn(move || {
            let store = ManifestStore;
            for _ in 0..200 {
                if let Ok(Some(status)) = store.load_status(&reader_root) {
                    assert!(status.vectors_inserted < 200);
                }
            }
        });
        let writers = (0..8)
            .map(|worker| {
                let root = root.clone();
                std::thread::spawn(move || {
                    let store = ManifestStore;
                    for iteration in 0..25 {
                        store
                            .write_status(
                                &root,
                                &IndexStatus {
                                    vectors_inserted: worker * 25 + iteration,
                                    ..IndexStatus::default()
                                },
                            )
                            .unwrap();
                    }
                })
            })
            .collect::<Vec<_>>();
        for writer in writers {
            writer.join().unwrap();
        }
        reader.join().unwrap();

        assert!(ManifestStore.load_status(&root).unwrap().is_some());
        assert!(temp
            .path()
            .join(".sindexer")
            .read_dir()
            .unwrap()
            .filter_map(Result::ok)
            .all(|entry| !entry.file_name().to_string_lossy().contains(".tmp.")));
    }
}
