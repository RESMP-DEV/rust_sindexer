//! End-to-end CLI coverage for usage-log failure recording.

#![cfg(feature = "mcp")]

use serde_json::Value;
use std::process::Output;
use tempfile::TempDir;
use tokio::process::Command;

async fn run_cli(
    args: &[&str],
    usage_log: &std::path::Path,
    exclusions: &std::path::Path,
) -> Output {
    Command::new(env!("CARGO_BIN_EXE_sindexer"))
        .args(args)
        .env_remove("EMBEDDING_URL")
        .env_remove("OPENAI_BASE_URL")
        .env(
            "SINDEXER_USAGE_LOG",
            usage_log.to_string_lossy().to_string(),
        )
        .env(
            "SINDEXER_EXCLUSIONS",
            exclusions.to_string_lossy().to_string(),
        )
        .env("RUST_LOG", "warn")
        .output()
        .await
        .unwrap()
}

#[tokio::test]
async fn failed_index_records_ok_false_with_error() {
    let base = TempDir::new().unwrap();
    let usage_log = base.path().join("usage.jsonl");
    // Path validation happens before telemetry, so the failure must occur
    // inside `cmd_index`: a hard exclusion fails closed there.
    let repo = base.path().join("excluded-repo");
    std::fs::create_dir_all(&repo).unwrap();
    let exclusions = base.path().join("exclusions.json");
    std::fs::write(
        &exclusions,
        serde_json::json!({
            "exclusions": [
                {
                    "path": repo.to_string_lossy(),
                    "name": "blocked",
                    "mode": "hard",
                    "reason": "test hard lane"
                }
            ]
        })
        .to_string(),
    )
    .unwrap();

    let output = run_cli(&["index", repo.to_str().unwrap()], &usage_log, &exclusions).await;
    assert!(!output.status.success());

    let line = std::fs::read_to_string(&usage_log).unwrap();
    let event: Value = serde_json::from_str(line.trim()).unwrap();
    assert_eq!(event["event"], "index");
    assert_eq!(event["ok"], false);
    assert!(event["error"]
        .as_str()
        .is_some_and(|error| !error.is_empty()));
    // An access-control failure recorded no fabricated zero counts and no
    // partial progress.
    assert!(event.get("files_processed").is_none());
    assert!(event.get("chunks_created").is_none());
    assert!(event.get("partial").is_none());
}
