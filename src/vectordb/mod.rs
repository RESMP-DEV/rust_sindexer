pub mod client;
pub mod local;

pub use client::{CollectionStats, Document, InsertRow, MilvusClient, SearchHit};
pub use local::LocalStore;

use anyhow::Result;
use sha2::{Digest, Sha256};

use crate::vectordb::client::milvus_id_for_chunk_id;
use std::borrow::Cow;
use std::env;
use std::path::{Path, PathBuf};
use tracing::{debug, info};

const COLLECTION_IDENTITY_ENV: &str = "SINDEXER_COLLECTION_IDENTITY";
const COLLECTION_ROOT_ENV: &str = "SINDEXER_COLLECTION_ROOT";

/// Selects between a local brute-force vector store and a remote Milvus instance.
pub enum VectorStore {
    Local(LocalStore),
    Milvus(MilvusClient),
}

impl VectorStore {
    pub async fn create_collection(&self, name: &str, dimension: usize) -> Result<()> {
        info!(collection = name, dimension, "creating collection");
        match self {
            Self::Local(store) => store.create_collection(name, dimension),
            Self::Milvus(client) => client.create_collection(name, dimension).await,
        }
    }

    pub async fn has_collection(&self, name: &str) -> Result<bool> {
        match self {
            Self::Local(store) => store.has_collection(name),
            Self::Milvus(client) => client.has_collection(name).await,
        }
    }

    pub async fn drop_collection(&self, name: &str) -> Result<()> {
        info!(collection = name, "dropping collection");
        match self {
            Self::Local(store) => store.drop_collection(name),
            Self::Milvus(client) => client.drop_collection(name).await,
        }
    }

    pub async fn upsert_batch(&self, collection: &str, data: &[InsertRow]) -> Result<usize> {
        debug!(collection, batch_size = data.len(), "inserting batch");
        match self {
            Self::Local(store) => {
                let docs: Vec<_> = data
                    .iter()
                    .map(|row| local::LocalDoc {
                        id: row.id.to_string(),
                        content: row.content.clone(),
                        vector: row.vector.clone(),
                        metadata: row.metadata.clone(),
                    })
                    .collect();
                let inserted = docs.len();
                store.insert_docs(collection, docs)?;
                Ok(inserted)
            }
            Self::Milvus(client) => client.upsert_batch(collection, data).await,
        }
    }

    pub async fn insert_batch(&self, collection: &str, data: &[InsertRow]) -> Result<usize> {
        debug!(collection, batch_size = data.len(), "inserting batch");
        match self {
            Self::Local(store) => {
                let docs: Vec<_> = data
                    .iter()
                    .map(|row| local::LocalDoc {
                        id: row.id.to_string(),
                        content: row.content.clone(),
                        vector: row.vector.clone(),
                        metadata: row.metadata.clone(),
                    })
                    .collect();
                let inserted = docs.len();
                store.insert_docs(collection, docs)?;
                Ok(inserted)
            }
            Self::Milvus(client) => client.insert_batch(collection, data).await,
        }
    }

    pub async fn search(
        &self,
        collection: &str,
        vector: &[f32],
        top_k: usize,
    ) -> Result<Vec<SearchHit>> {
        debug!(collection, top_k, "searching vector store");
        match self {
            Self::Local(store) => store.search(collection, vector, top_k),
            Self::Milvus(client) => client.search(collection, vector, top_k).await,
        }
    }

    pub async fn list_collections(&self) -> Result<Vec<String>> {
        match self {
            Self::Local(store) => Ok(store.list_collections()),
            Self::Milvus(client) => client.list_collections().await,
        }
    }

    pub async fn collection_stats(&self, name: &str) -> Result<CollectionStats> {
        match self {
            Self::Local(store) => Ok(CollectionStats {
                row_count: store.collection_size(name) as u64,
            }),
            Self::Milvus(client) => client.collection_stats(name).await,
        }
    }

    pub async fn delete_by_relative_paths(
        &self,
        collection: &str,
        relative_paths: &[String],
    ) -> Result<()> {
        if relative_paths.is_empty() {
            return Ok(());
        }
        debug!(
            collection,
            path_count = relative_paths.len(),
            "deleting by relative paths"
        );
        match self {
            Self::Local(store) => store.delete_by_filter(collection, relative_paths),
            Self::Milvus(client) => {
                let filter = build_relative_path_milvus_filter(relative_paths);
                client.delete(collection, &filter).await
            }
        }
    }

    /// Delete only the listed chunk primary keys.
    ///
    /// This is the preferred incremental-update path. A whole-file delete
    /// tombstones every chunk that is about to be upserted again; a primary-key
    /// delete touches only chunks whose stable IDs disappeared.
    pub async fn delete_by_ids(&self, collection: &str, chunk_ids: &[String]) -> Result<()> {
        if chunk_ids.is_empty() {
            return Ok(());
        }
        debug!(
            collection,
            chunk_count = chunk_ids.len(),
            "deleting by chunk ids"
        );
        match self {
            Self::Local(store) => {
                let ids = chunk_ids
                    .iter()
                    .map(|id| milvus_id_for_chunk_id(id).to_string())
                    .collect::<Vec<_>>();
                store.delete_by_ids(collection, &ids)
            }
            Self::Milvus(client) => {
                let ids = chunk_ids
                    .iter()
                    .map(|id| milvus_id_for_chunk_id(id))
                    .collect::<Vec<_>>();
                client.delete_by_ids(collection, &ids).await
            }
        }
    }
}

fn build_relative_path_milvus_filter(relative_paths: &[String]) -> String {
    let serialized = relative_paths
        .iter()
        .map(|path| serde_json::to_string(path).expect("relative path must serialize"))
        .collect::<Vec<_>>()
        .join(", ");
    format!("metadata[\"relative_path\"] in [{serialized}]")
}

/// Generate a sanitized, hashed collection name from a filesystem path or
/// an operator-provided stable collection identity.
///
/// Milvus collection names must:
/// - Start with a letter or underscore
/// - Contain only alphanumeric characters and underscores
/// - Be at most 255 characters
///
/// By default, this function takes the last path component as a human-readable
/// prefix, sanitizes it, and appends a truncated SHA-256 hash of the full path
/// for uniqueness. Set `SINDEXER_COLLECTION_IDENTITY` together with
/// `SINDEXER_COLLECTION_ROOT` to make multiple hosts with different checkout
/// paths share stable, path-scoped collections. Descendant codebases append
/// their path relative to the configured root so separate projects cannot
/// alias the root collection or one another.
pub fn collection_name_from_path(path: &Path) -> String {
    let path = &normalize_collection_path(path);
    let identity = env::var(COLLECTION_IDENTITY_ENV).ok();
    let root = env::var(COLLECTION_ROOT_ENV).ok();
    let identity = scoped_collection_identity(path, identity.as_deref(), root.as_deref());
    collection_name_from_path_with_identity(path, identity.as_deref())
}

/// Normalizes a path for collection identity: `Components` collapses
/// duplicate and trailing separators so `/a/b/` and `/a/b` hash to the same
/// collection, and drops `.` segments. Parent components (`..`) are kept
/// unresolved: a symlinked directory followed by `..` resolves differently on
/// disk than a lexically folded path, so folding here would alias distinct
/// checkouts. The one exception is an anchored path with no normal component
/// to consume: `/..` is `/`, so leading parents are dropped there just as the
/// filesystem does. Relative paths keep their leading `..`.
pub(crate) fn normalize_collection_path(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    let mut anchored = false;
    let mut has_normal = false;
    for component in path.components() {
        match component {
            std::path::Component::CurDir => {}
            std::path::Component::RootDir => {
                anchored = true;
                has_normal = false;
                normalized.push(component.as_os_str());
            }
            std::path::Component::Prefix(prefix) => {
                // A bare drive prefix (`C:`) is drive-relative: it does not
                // consume a leading `..`. Verbatim prefixes (`\\?\C:\`) carry
                // their own root, so they are anchored.
                anchored = prefix.kind().is_verbatim();
                has_normal = false;
                normalized.push(prefix.as_os_str());
            }
            std::path::Component::ParentDir => {
                // A parent above an anchored root has nowhere to go. Once a
                // normal component has been seen, `..` stays unresolved: that
                // component may be a symlink, so folding it here would select
                // a different checkout than the filesystem resolves.
                if anchored && !has_normal {
                    continue;
                }
                normalized.push(component.as_os_str());
            }
            component => {
                normalized.push(component.as_os_str());
                if matches!(component, std::path::Component::Normal(_)) {
                    has_normal = true;
                }
            }
        }
    }
    normalized
}

fn scoped_collection_identity(
    path: &Path,
    identity: Option<&str>,
    root: Option<&str>,
) -> Option<String> {
    let identity = identity.and_then(non_empty_trimmed)?;
    let root = root.and_then(non_empty_trimmed)?;
    let path = path
        .canonicalize()
        .map(|canonical| normalize_collection_path(&canonical))
        .unwrap_or_else(|_| normalize_collection_path(path));
    let root = Path::new(root)
        .canonicalize()
        .map(|canonical| normalize_collection_path(&canonical))
        .unwrap_or_else(|_| normalize_collection_path(Path::new(root)));
    let relative = path.strip_prefix(root).ok()?;

    if relative.as_os_str().is_empty() {
        Some(identity.to_string())
    } else {
        // Normalize to forward slashes so the identity is identical across
        // hosts regardless of platform path separator (a Windows checkout
        // must produce the same collection identity as macOS/Linux).
        let relative_normalized = relative
            .components()
            .map(|component| component.as_os_str().to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join("/");
        Some(format!("{identity}/{relative_normalized}"))
    }
}

fn collection_name_from_path_with_identity(path: &Path, identity: Option<&str>) -> String {
    let identity = identity.and_then(non_empty_trimmed);
    let collection_identity = identity
        .map(Cow::Borrowed)
        .unwrap_or_else(|| Cow::Owned(path.to_string_lossy().into_owned()));

    // Hash the collection identity (provided identity or full path) for uniqueness.
    let mut hasher = Sha256::new();
    hasher.update(collection_identity.as_bytes());
    let hash = hex::encode(hasher.finalize());
    let hash_prefix = &hash[..16];

    // Extract and sanitize the last component for readability
    let prefix = identity
        .and_then(identity_prefix)
        .or_else(|| path.file_name().and_then(|s| s.to_str()))
        .unwrap_or("collection");

    let sanitized: String = prefix
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();

    // Ensure it starts with a letter or underscore
    let sanitized = if sanitized
        .chars()
        .next()
        .map(|c| c.is_ascii_digit())
        .unwrap_or(true)
    {
        format!("_{}", sanitized)
    } else {
        sanitized
    };

    // Truncate prefix if needed to fit within 255 chars with hash
    let max_prefix_len = 255 - 1 - hash_prefix.len(); // 1 for underscore separator
    let prefix_part = if sanitized.len() > max_prefix_len {
        &sanitized[..max_prefix_len]
    } else {
        &sanitized
    };

    format!("{}_{}", prefix_part, hash_prefix)
}

fn non_empty_trimmed(value: &str) -> Option<&str> {
    let value = value.trim();
    if value.is_empty() {
        None
    } else {
        Some(value)
    }
}

fn identity_prefix(identity: &str) -> Option<&str> {
    Path::new(identity)
        .file_name()
        .and_then(|s| s.to_str())
        .and_then(non_empty_trimmed)
        .or_else(|| non_empty_trimmed(identity))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// IDX-008: trailing separators must not change the collection name.
    #[test]
    fn trailing_slash_paths_share_collection_identity() {
        assert_eq!(
            collection_name_from_path(Path::new("/tmp/toolbelt")),
            collection_name_from_path(Path::new("/tmp/toolbelt/"))
        );
        assert_eq!(
            collection_name_from_path(Path::new("/tmp/a//b///")),
            collection_name_from_path(Path::new("/tmp/a/b"))
        );
        // Root edge case: `/` normalizes to itself, never to an empty path.
        assert_eq!(
            collection_name_from_path(Path::new("/")),
            collection_name_from_path(Path::new("//"))
        );
        assert_eq!(
            collection_name_from_path(Path::new("//")),
            collection_name_from_path(Path::new("/"))
        );
    }

    /// IDX-008: the scoped identity mode normalizes trailing slashes on the
    /// repo root and on the configured root.
    #[test]
    fn scoped_identity_ignores_trailing_slashes() {
        let base = tempfile::tempdir().unwrap();
        std::fs::create_dir(base.path().join("fleet")).unwrap();
        let root = base.path().canonicalize().unwrap();
        let fleet = root.join("fleet");
        let root_str = root.to_str().unwrap().to_string();
        let fleet_str = fleet.to_str().unwrap().to_string();
        assert_eq!(
            scoped_collection_identity(
                Path::new(&format!("{fleet_str}/")),
                Some("shared"),
                Some(&root_str)
            ),
            Some("shared/fleet".to_string())
        );
        assert_eq!(
            scoped_collection_identity(
                Path::new(&fleet_str),
                Some("shared"),
                Some(&format!("{root_str}/"))
            ),
            Some("shared/fleet".to_string())
        );
        assert_eq!(
            scoped_collection_identity(
                Path::new(&format!("{root_str}/")),
                Some("shared"),
                Some(&root_str)
            ),
            Some("shared".to_string())
        );
    }

    #[tokio::test]
    async fn local_delete_by_ids_matches_insert_primary_keys() {
        let collection = format!("test_{}", uuid::Uuid::new_v4());
        let store = VectorStore::Local(LocalStore::new());
        store.create_collection(&collection, 1).await.unwrap();
        let chunk_id = "src/a.rs:fallback:abc".to_string();
        let row = InsertRow {
            id: milvus_id_for_chunk_id(&chunk_id),
            content: "hello".to_string(),
            vector: vec![1.0],
            metadata: serde_json::json!({"relative_path": "src/a.rs"}),
        };
        store.insert_batch(&collection, &[row]).await.unwrap();
        assert_eq!(
            store.collection_stats(&collection).await.unwrap().row_count,
            1
        );

        store.delete_by_ids(&collection, &[chunk_id]).await.unwrap();

        assert_eq!(
            store.collection_stats(&collection).await.unwrap().row_count,
            0
        );
        store.drop_collection(&collection).await.unwrap();
    }

    #[test]
    fn test_collection_name_basic() {
        let path = PathBuf::from("/home/user/my-project");
        let name = collection_name_from_path_with_identity(&path, None);
        assert!(name.starts_with("my_project_"));
        assert!(name.len() <= 255);
    }

    #[test]
    fn test_collection_name_numeric_start() {
        let path = PathBuf::from("/home/user/123project");
        let name = collection_name_from_path_with_identity(&path, None);
        assert!(name.starts_with('_'));
    }

    #[test]
    fn test_collection_name_special_chars() {
        let path = PathBuf::from("/home/user/my.project-name@v2");
        let name = collection_name_from_path_with_identity(&path, None);
        assert!(!name.contains('.'));
        assert!(!name.contains('-'));
        assert!(!name.contains('@'));
    }

    #[test]
    fn test_collection_name_uniqueness() {
        let path1 = PathBuf::from("/home/user/project");
        let path2 = PathBuf::from("/home/other/project");
        let name1 = collection_name_from_path_with_identity(&path1, None);
        let name2 = collection_name_from_path_with_identity(&path2, None);
        assert_ne!(name1, name2);
    }

    #[test]
    fn test_collection_name_identity_overrides_absolute_path() {
        let mac_path = PathBuf::from("/Users/kearm/AlphaHENG");
        let linux_path = PathBuf::from("/home/kearm/AlphaHENG");

        let mac_name = collection_name_from_path_with_identity(&mac_path, Some("AlphaHENG"));
        let linux_name = collection_name_from_path_with_identity(&linux_path, Some("AlphaHENG"));

        assert_eq!(mac_name, linux_name);
        assert!(mac_name.starts_with("AlphaHENG_"));
    }

    #[test]
    fn test_scoped_identity_keeps_root_stable_across_hosts() {
        let identity = Some("AlphaHENG@nomic768");
        let mac_path = PathBuf::from("/Users/kearm/AlphaHENG");
        let linux_path = PathBuf::from("/home/kearm/AlphaHENG");

        let mac_identity =
            scoped_collection_identity(&mac_path, identity, Some("/Users/kearm/AlphaHENG"));
        let linux_identity =
            scoped_collection_identity(&linux_path, identity, Some("/home/kearm/AlphaHENG"));

        assert_eq!(mac_identity, linux_identity);
        assert_eq!(mac_identity.as_deref(), identity);
    }

    #[test]
    fn test_scoped_identity_namespaces_nested_codebases() {
        let identity = Some("AlphaHENG@nomic768");
        let mac_path = PathBuf::from("/Users/kearm/AlphaHENG/contrib/gigatoken");
        let linux_path = PathBuf::from("/home/kearm/AlphaHENG/contrib/gigatoken");

        let mac_identity =
            scoped_collection_identity(&mac_path, identity, Some("/Users/kearm/AlphaHENG"));
        let linux_identity =
            scoped_collection_identity(&linux_path, identity, Some("/home/kearm/AlphaHENG"));

        assert_eq!(mac_identity, linux_identity);
        assert_eq!(
            mac_identity.as_deref(),
            Some("AlphaHENG@nomic768/contrib/gigatoken")
        );
        let collection =
            collection_name_from_path_with_identity(&mac_path, mac_identity.as_deref());
        assert!(collection.starts_with("gigatoken_"));
    }

    #[test]
    fn test_scoped_identity_does_not_escape_configured_root() {
        let path = PathBuf::from("/Users/kearm/PrismML-Bonsai-MLX-Metal");
        let identity = scoped_collection_identity(
            &path,
            Some("AlphaHENG@nomic768"),
            Some("/Users/kearm/AlphaHENG"),
        );

        assert!(identity.is_none());
    }

    #[test]
    fn test_scoped_identity_requires_a_root() {
        let path = PathBuf::from("/Users/kearm/AlphaHENG");
        let identity = scoped_collection_identity(&path, Some("AlphaHENG@nomic768"), None);

        assert!(identity.is_none());
    }

    #[test]
    fn test_collection_name_blank_identity_falls_back_to_path() {
        let path1 = PathBuf::from("/home/user/project");
        let path2 = PathBuf::from("/home/other/project");
        let name1 = collection_name_from_path_with_identity(&path1, Some("  "));
        let name2 = collection_name_from_path_with_identity(&path2, Some(""));

        assert_ne!(name1, name2);
    }

    #[test]
    fn test_normalize_collection_path_strips_separators_and_curdir() {
        assert_eq!(
            normalize_collection_path(Path::new("/tmp/toolbelt/")),
            normalize_collection_path(Path::new("/tmp/./toolbelt"))
        );
        assert_ne!(
            normalize_collection_path(Path::new("/tmp/a/../toolbelt")),
            normalize_collection_path(Path::new("/tmp/toolbelt"))
        );
    }

    #[test]
    fn test_normalize_collection_path_preserves_parent_components() {
        // `..` must stay unresolved: a symlinked directory followed by `..`
        // resolves differently on disk than a lexically folded path.
        assert_eq!(
            normalize_collection_path(Path::new("/tmp/base/symlink/../repo")),
            Path::new("/tmp/base/symlink/../repo")
        );
        assert_eq!(
            normalize_collection_path(Path::new("../other")),
            Path::new("../other")
        );
        assert_eq!(
            normalize_collection_path(Path::new("../../other")),
            Path::new("../../other")
        );
        assert_eq!(
            normalize_collection_path(Path::new("a/../other")),
            Path::new("a/../other")
        );
    }

    #[test]
    fn test_normalize_collection_path_drops_parents_above_an_anchored_root() {
        // `/..` cannot climb above `/`, so equivalent spellings must share a
        // collection. This holds even when a symlink is involved: the root
        // itself is never a symlink component that `..` could consume.
        assert_eq!(
            normalize_collection_path(Path::new("/../foo")),
            Path::new("/foo")
        );
        assert_eq!(
            normalize_collection_path(Path::new("/../../foo")),
            Path::new("/foo")
        );
        // After a normal component the parent stays unresolved, because that
        // component may be a symlink.
        assert_eq!(
            normalize_collection_path(Path::new("/a/../../foo")),
            Path::new("/a/../../foo")
        );
    }

    #[cfg(windows)]
    #[test]
    fn test_normalize_collection_path_keeps_drive_relative_parents() {
        // `C:..\foo` is drive-relative and must keep `..`; a verbatim disk
        // prefix includes its root, so a parent above it has nowhere to go.
        assert_eq!(
            normalize_collection_path(Path::new("C:..\\foo")),
            Path::new("C:..\\foo")
        );
        assert_eq!(
            normalize_collection_path(Path::new(r"\\?\C:\..\foo")),
            Path::new(r"\\?\C:\foo")
        );
    }

    #[test]
    fn test_scoped_identity_normalizes_nonexistent_root() {
        let base = std::env::temp_dir().join(format!("sindexer-scoped-{}", uuid::Uuid::new_v4()));
        let root = base.join("root");
        let codebase = base.join("root").join("repo");
        assert!(!root.exists());

        let root_with_duplicate_separator = format!("{}//", root.display());
        assert_eq!(
            scoped_collection_identity(
                &codebase,
                Some("shared"),
                Some(&root_with_duplicate_separator)
            ),
            Some("shared/repo".to_string())
        );

        let root_with_trailing_separator = format!("{}/", root.display());
        assert_eq!(
            scoped_collection_identity(
                &codebase,
                Some("shared"),
                Some(&root_with_trailing_separator)
            ),
            Some("shared/repo".to_string())
        );
    }
}
