//! Hard and soft index exclusions shared by the CLI and MCP surfaces.
//!
//! The authority is `config/index-exclusions.json` in the agent-grounding
//! checkout, overridable with `SINDEXER_EXCLUSIONS` for tests and isolated
//! machines. A hard exclusion refuses index, update, search, and overview; a
//! soft exclusion warns and allows an explicitly requested access. `clear` is
//! never blocked so a leaked index can still be removed.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{anyhow, Context, Result};
use serde::Deserialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExclusionMode {
    Hard,
    Soft,
}

#[derive(Debug, Clone)]
pub struct Exclusion {
    pub path: PathBuf,
    /// Canonical path used for matching; resolves symlinks and `..` when the
    /// path exists so an alias cannot evade a hard exclusion.
    canonical: PathBuf,
    pub name: String,
    pub mode: ExclusionMode,
    pub reason: String,
}

#[derive(Deserialize)]
struct ExclusionsFile {
    exclusions: Vec<ExclusionEntry>,
}

#[derive(Deserialize)]
struct ExclusionEntry {
    path: String,
    #[serde(default)]
    name: Option<String>,
    mode: String,
    reason: String,
}

/// Return the exclusion file for this process, if one is configured.
pub fn exclusions_file() -> Option<PathBuf> {
    if let Ok(path) = std::env::var("SINDEXER_EXCLUSIONS") {
        if !path.trim().is_empty() {
            return Some(PathBuf::from(path));
        }
    }
    let home = std::env::var("HOME").ok()?;
    Some(
        PathBuf::from(home)
            .join("agent-grounding")
            .join("config")
            .join("index-exclusions.json"),
    )
}

/// Load and validate every exclusion from one JSON file.
pub fn load_from(file: &Path) -> Result<Vec<Exclusion>> {
    match std::fs::metadata(file) {
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => {
            return Err(anyhow!(error))
                .with_context(|| format!("checking exclusion file {}", file.display()))
        }
    }
    let raw = std::fs::read_to_string(file)
        .with_context(|| format!("reading exclusion file {}", file.display()))?;
    let parsed: ExclusionsFile = serde_json::from_str(&raw)
        .with_context(|| format!("parsing exclusion file {}", file.display()))?;
    let mut exclusions = Vec::with_capacity(parsed.exclusions.len());
    for entry in parsed.exclusions {
        let path = PathBuf::from(&entry.path);
        if !path.is_absolute() {
            return Err(anyhow!("exclusion path must be absolute: {}", entry.path));
        }
        let mode = match entry.mode.as_str() {
            "hard" => ExclusionMode::Hard,
            "soft" => ExclusionMode::Soft,
            other => return Err(anyhow!("exclusion mode must be hard or soft: {other}")),
        };
        if entry.reason.trim().is_empty() {
            return Err(anyhow!(
                "exclusion reason must be non-empty: {}",
                entry.path
            ));
        }
        let name = entry.name.unwrap_or_else(|| path_name(&path));
        let canonical = normalize(&path);
        exclusions.push(Exclusion {
            path,
            canonical,
            name,
            mode,
            reason: entry.reason,
        });
    }
    Ok(exclusions)
}

/// Load exclusions from the configured file; no file means no exclusions.
pub fn load() -> Result<Vec<Exclusion>> {
    static CACHE: OnceLock<Result<Vec<Exclusion>, String>> = OnceLock::new();
    let cached = CACHE.get_or_init(|| load_uncached().map_err(|error| error.to_string()));
    match cached {
        Ok(exclusions) => Ok(exclusions.clone()),
        Err(error) => Err(anyhow!("{error}")),
    }
}

fn load_uncached() -> Result<Vec<Exclusion>> {
    let Some(file) = exclusions_file() else {
        return Ok(Vec::new());
    };
    if !file.exists() {
        // A missing default file is only an error when the agent-grounding
        // checkout exists: then the policy was deleted, and failing open would
        // re-admit every excluded path. Machines without the checkout have no
        // policy to enforce.
        let grounding = file.parent().and_then(Path::parent);
        if grounding.is_some_and(Path::exists) {
            return Err(anyhow!(
                "exclusion file missing from agent-grounding: {}",
                file.display()
            ));
        }
        return Ok(Vec::new());
    }
    load_from(&file)
}

pub(crate) fn normalize(path: &Path) -> PathBuf {
    if let Ok(canonical) = std::fs::canonicalize(path) {
        return canonical;
    }
    normalize_with_missing_tail(path)
}

/// Canonicalize the longest existing ancestor, then append the missing tail.
///
/// `std::fs::canonicalize` fails when any component is absent, and a purely
/// lexical fallback would leave macOS `/var` unexpanded while the exclusion
/// path canonicalizes to `/private/var`. Resolving the existing prefix keeps
/// both sides on the same spelling.
fn normalize_with_missing_tail(path: &Path) -> PathBuf {
    use std::path::Component;
    let absolute = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let components: Vec<Component<'_>> = absolute.components().collect();
    let mut current = PathBuf::new();
    let mut best: Option<PathBuf> = None;
    let mut best_index = 0;
    for (index, component) in components.iter().enumerate() {
        current.push(component.as_os_str());
        if let Ok(canonical) = std::fs::canonicalize(&current) {
            best = Some(canonical);
            best_index = index + 1;
        }
    }
    let mut normalized = best.unwrap_or_else(|| PathBuf::from("/"));
    for component in components.iter().skip(best_index) {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                normalized.pop();
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    normalized
}

fn path_name(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_else(|| path.display().to_string())
}

/// Return the exclusion whose canonical path matches or contains `path`.
pub fn find(path: &Path) -> Result<Option<Exclusion>> {
    Ok(find_in(&load()?, path))
}

/// Match `path` against an already loaded exclusion list.
pub fn find_in(exclusions: &[Exclusion], path: &Path) -> Option<Exclusion> {
    let target = normalize(path);
    exclusions
        .iter()
        .find(|exclusion| target == exclusion.canonical || target.starts_with(&exclusion.canonical))
        .cloned()
}

/// Refuse a hard-excluded path; warn for a soft-excluded one.
pub fn check_access(path: &Path, action: &str) -> Result<()> {
    check_access_in(&load()?, path, action)
}

/// Refuse a hard-excluded path; warn for a soft-excluded one, using an
/// already loaded exclusion list.
pub fn check_access_in(exclusions: &[Exclusion], path: &Path, action: &str) -> Result<()> {
    if let Some(exclusion) = find_in(exclusions, path) {
        match exclusion.mode {
            ExclusionMode::Hard => {
                return Err(anyhow!(
                    "refusing to {} hard-excluded path {}: {}",
                    action,
                    path.display(),
                    exclusion.reason
                ));
            }
            ExclusionMode::Soft => {
                tracing::warn!(
                    path = %path.display(),
                    reason = %exclusion.reason,
                    action,
                    "soft-excluded path accessed only because it was requested explicitly"
                );
            }
        }
    }
    Ok(())
}

/// Build the `status: excluded` payload for a path, if it is excluded.
pub fn status_payload(path: &Path) -> Result<Option<serde_json::Value>> {
    let Some(exclusion) = find(path)? else {
        return Ok(None);
    };
    Ok(Some(serde_json::json!({
        "status": "excluded",
        "mode": match exclusion.mode {
            ExclusionMode::Hard => "hard",
            ExclusionMode::Soft => "soft",
        },
        "reason": exclusion.reason,
        "path": path.display().to_string(),
    })))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn write(file: &Path, body: &str) {
        std::fs::write(file, body).unwrap();
    }

    #[test]
    fn parses_hard_and_soft_entries() {
        let dir = tempdir().unwrap();
        let file = dir.path().join("exclusions.json");
        write(
            &file,
            r#"{"schema_version":1,"exclusions":[
                {"path":"/tmp/isolated","mode":"hard","reason":"isolated lane"},
                {"path":"/tmp/frontend","name":"frontend","mode":"soft","reason":"not a search target"}
            ]}"#,
        );
        let exclusions = load_from(&file).unwrap();
        assert_eq!(exclusions.len(), 2);
        assert_eq!(exclusions[0].name, "isolated");
        assert_eq!(exclusions[0].mode, ExclusionMode::Hard);
        assert_eq!(exclusions[1].name, "frontend");
        assert_eq!(exclusions[1].mode, ExclusionMode::Soft);
    }

    #[test]
    fn missing_file_means_no_exclusions() {
        let dir = tempdir().unwrap();
        assert!(load_from(&dir.path().join("absent.json"))
            .unwrap()
            .is_empty());
    }

    #[test]
    fn rejects_relative_paths() {
        let dir = tempdir().unwrap();
        let file = dir.path().join("exclusions.json");
        write(
            &file,
            r#"{"exclusions":[{"path":"relative/repo","mode":"hard","reason":"x"}]}"#,
        );
        assert!(load_from(&file).is_err());
    }

    #[test]
    fn rejects_unknown_modes() {
        let dir = tempdir().unwrap();
        let file = dir.path().join("exclusions.json");
        write(
            &file,
            r#"{"exclusions":[{"path":"/tmp/repo","mode":"medium","reason":"x"}]}"#,
        );
        assert!(load_from(&file).is_err());
    }

    #[test]
    fn rejects_empty_reasons() {
        let dir = tempdir().unwrap();
        let file = dir.path().join("exclusions.json");
        write(
            &file,
            r#"{"exclusions":[{"path":"/tmp/repo","mode":"hard","reason":"  "}]}"#,
        );
        assert!(load_from(&file).is_err());
    }

    #[test]
    fn symlink_alias_cannot_bypass_hard_exclusion() {
        let dir = tempdir().unwrap();
        let isolated = dir.path().join("isolated");
        let alias = dir.path().join("alias");
        std::fs::create_dir(&isolated).unwrap();
        std::os::unix::fs::symlink(&isolated, &alias).unwrap();
        let file = dir.path().join("exclusions.json");
        write(
            &file,
            &format!(
                r#"{{"exclusions":[{{"path":{},"mode":"hard","reason":"isolated"}}]}}"#,
                serde_json::to_string(&isolated.to_string_lossy()).unwrap()
            ),
        );
        let exclusions = load_from(&file).unwrap();
        assert!(find_in(&exclusions, &alias).is_some());
    }

    #[test]
    fn parent_component_cannot_bypass_hard_exclusion() {
        let dir = tempdir().unwrap();
        let isolated = dir.path().join("isolated");
        std::fs::create_dir(&isolated).unwrap();
        let alias = dir.path().join("sub").join("..").join("isolated");
        let file = dir.path().join("exclusions.json");
        write(
            &file,
            &format!(
                r#"{{"exclusions":[{{"path":{},"mode":"hard","reason":"isolated"}}]}}"#,
                serde_json::to_string(&isolated.to_string_lossy()).unwrap()
            ),
        );
        let exclusions = load_from(&file).unwrap();
        assert!(find_in(&exclusions, &alias).is_some());
    }

    #[test]
    fn subdirectory_of_excluded_path_is_excluded() {
        let dir = tempdir().unwrap();
        let isolated = dir.path().join("isolated");
        let source = isolated.join("src");
        std::fs::create_dir_all(&source).unwrap();
        let file = dir.path().join("exclusions.json");
        write(
            &file,
            &format!(
                r#"{{"exclusions":[{{"path":{},"mode":"hard","reason":"isolated"}}]}}"#,
                serde_json::to_string(&isolated.to_string_lossy()).unwrap()
            ),
        );
        let exclusions = load_from(&file).unwrap();
        assert!(find_in(&exclusions, &source).is_some());
    }
}
