//! Hard and soft index exclusions shared by the CLI and MCP surfaces.
//!
//! The authority is `config/index-exclusions.json` in the agent-grounding
//! checkout, overridable with `SINDEXER_EXCLUSIONS` for tests and isolated
//! machines. A hard exclusion refuses index, update, search, and overview; a
//! soft exclusion warns and allows an explicitly requested access. `clear` is
//! never blocked so a leaked index can still be removed.

use std::path::{Path, PathBuf};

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
    if !file.exists() {
        return Ok(Vec::new());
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
        exclusions.push(Exclusion {
            path,
            name,
            mode,
            reason: entry.reason,
        });
    }
    Ok(exclusions)
}

/// Load exclusions from the configured file; no file means no exclusions.
pub fn load() -> Result<Vec<Exclusion>> {
    match exclusions_file() {
        Some(file) => load_from(&file),
        None => Ok(Vec::new()),
    }
}

fn normalize(path: &Path) -> PathBuf {
    std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf())
}

fn path_name(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_else(|| path.display().to_string())
}

/// Return the exclusion whose normalized path matches `path`.
pub fn find(path: &Path) -> Result<Option<Exclusion>> {
    let target = normalize(path);
    Ok(load()?
        .into_iter()
        .find(|exclusion| normalize(&exclusion.path) == target))
}

/// Refuse a hard-excluded path; warn for a soft-excluded one.
pub fn check_access(path: &Path, action: &str) -> Result<()> {
    if let Some(exclusion) = find(path)? {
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
}
