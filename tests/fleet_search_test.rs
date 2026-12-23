//! End-to-end CLI coverage for `sindexer search --fleet` and the fail-closed
//! single-repo search path.

#![cfg(feature = "mcp")]

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::Output;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::process::Command;

const CONTENT: &str = "pub fn fleet_marker() {}";

struct MockServer {
    base_url: String,
    handle: tokio::task::JoinHandle<()>,
}

impl MockServer {
    fn abort(&self) {
        self.handle.abort();
    }
}

struct MilvusScript {
    has_collection: bool,
    search: Value,
    stats: Value,
}

fn write_repo(path: &Path, content: &str) {
    std::fs::create_dir_all(path.join("src")).unwrap();
    std::fs::write(path.join("src/lib.rs"), format!("{content}\n")).unwrap();
}

fn write_empty_exclusions(file: &Path) {
    std::fs::write(file, json!({"exclusions": []}).to_string()).unwrap();
}

fn write_exclusions(file: &Path, hard: &Path, soft: &Path) {
    std::fs::write(
        file,
        json!({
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
}

fn write_empty_targets(file: &Path) {
    std::fs::write(
        file,
        json!({"active_primary": [], "non_git_roots": []}).to_string(),
    )
    .unwrap();
}

/// Mirrors `splitter::extractor::generate_chunk_id` so the Milvus mock can
/// return the same chunk identity the Tantivy index stored, allowing vector
/// and lexical hits to merge inside each root.
fn chunk_id(relative_path: &str, start_line: u32, content: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(relative_path.as_bytes());
    hasher.update(start_line.to_le_bytes());
    hasher.update(content.as_bytes());
    hex::encode(hasher.finalize())
}

fn lexical_cache_dir(cache_root: &Path, repo: &Path) -> PathBuf {
    let digest = hex::encode(Sha256::digest(repo.to_string_lossy().as_bytes()));
    cache_root
        .join("sindexer")
        .join("lexical-indexes")
        .join(digest)
}

async fn run_cli(
    args: &[&str],
    cache: &Path,
    exclusions: &Path,
    extra_env: &[(&str, String)],
) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_sindexer"));
    for key in [
        "EMBEDDING_URL",
        "OPENAI_BASE_URL",
        "EMBEDDING_API_KEY",
        "OPENAI_API_KEY",
        "EMBEDDING_MODEL",
        "EMBEDDING_DIMENSION",
        "MILVUS_URL",
        "MILVUS_ADDRESS",
        "MILVUS_TOKEN",
        "SINDEXER_COLLECTION_IDENTITY",
        "SINDEXER_COLLECTION_ROOT",
        "SINDEXER_AUTO_EMBEDDING",
        "SINDEXER_EXCLUSIONS",
        "SINDEXER_USAGE_LOG",
        "XDG_CACHE_HOME",
        "RUST_LOG",
    ] {
        command.env_remove(key);
    }
    command
        .env("XDG_CACHE_HOME", cache)
        .env("SINDEXER_EXCLUSIONS", exclusions)
        .env("SINDEXER_USAGE_LOG", "0")
        .env("SINDEXER_AUTO_EMBEDDING", "0")
        .env("RUST_LOG", "warn");
    for (key, value) in extra_env {
        command.env(key, value);
    }
    command
        .args(args)
        .output()
        .await
        .expect("failed to run sindexer")
}

async fn build_lexical(repo: &Path, cache: &Path, exclusions: &Path) {
    let output = run_cli(&["index", &repo.to_string_lossy()], cache, exclusions, &[]).await;
    assert!(
        output.status.success(),
        "index failed for {}\nstdout: {}\nstderr: {}",
        repo.display(),
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

fn parse_stdout(output: &Output) -> Value {
    serde_json::from_slice(&output.stdout).unwrap_or_else(|error| {
        panic!(
            "stdout is not JSON ({error})\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        )
    })
}

fn assert_failure_contains(output: &Output, needle: &str) {
    assert!(
        !output.status.success(),
        "expected failure, got success\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains(needle),
        "stderr missing {needle:?}\nstderr: {stderr}"
    );
}

async fn read_http_request(stream: &mut TcpStream) -> String {
    let mut buffer = Vec::new();
    let mut chunk = [0u8; 4096];
    let mut content_length: Option<usize> = None;
    loop {
        let read = stream.read(&mut chunk).await.unwrap_or(0);
        if read == 0 {
            break;
        }
        buffer.extend_from_slice(&chunk[..read]);
        if let Some(header_end) = buffer.windows(4).position(|window| window == b"\r\n\r\n") {
            if content_length.is_none() {
                let headers = String::from_utf8_lossy(&buffer[..header_end]);
                content_length = headers.lines().find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    name.eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse::<usize>().ok())
                        .flatten()
                });
            }
            let body_len = buffer.len() - header_end - 4;
            if body_len >= content_length.unwrap_or(0) {
                break;
            }
        }
    }
    String::from_utf8_lossy(&buffer).into_owned()
}

async fn write_response(stream: &mut TcpStream, status: &str, body: &str) {
    let response = format!(
        "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    let _ = stream.write_all(response.as_bytes()).await;
}

async fn spawn_embedding_server(requests: Arc<AtomicUsize>) -> MockServer {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let body = json!({
        "data": [{"embedding": [0.1, 0.2, 0.3]}],
        "model": "test",
        "usage": {"prompt_tokens": 1, "total_tokens": 1}
    })
    .to_string();
    let handle = tokio::spawn(async move {
        loop {
            let accept = tokio::time::timeout(Duration::from_secs(30), listener.accept()).await;
            let Ok(Ok((mut stream, _))) = accept else {
                break;
            };
            let _ = read_http_request(&mut stream).await;
            requests.fetch_add(1, Ordering::SeqCst);
            write_response(&mut stream, "200 OK", &body).await;
        }
    });
    MockServer {
        base_url: format!("http://{addr}"),
        handle,
    }
}

async fn spawn_embedding_error_server() -> MockServer {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        loop {
            let accept = tokio::time::timeout(Duration::from_secs(30), listener.accept()).await;
            let Ok(Ok((mut stream, _))) = accept else {
                break;
            };
            let _ = read_http_request(&mut stream).await;
            write_response(
                &mut stream,
                "400 Bad Request",
                r#"{"error":"embedding backend rejected the query"}"#,
            )
            .await;
        }
    });
    MockServer {
        base_url: format!("http://{addr}"),
        handle,
    }
}

async fn spawn_milvus_server(script: MilvusScript) -> MockServer {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        loop {
            let accept = tokio::time::timeout(Duration::from_secs(30), listener.accept()).await;
            let Ok(Ok((mut stream, _))) = accept else {
                break;
            };
            let request = read_http_request(&mut stream).await;
            let path = request
                .lines()
                .next()
                .and_then(|line| line.split_whitespace().nth(1))
                .unwrap_or("");
            let body = if path.ends_with("/collections/has") {
                json!({"code": 0, "data": {"has": script.has_collection}})
            } else if path.ends_with("/entities/search") {
                script.search.clone()
            } else if path.ends_with("/collections/get_stats") {
                script.stats.clone()
            } else {
                json!({"code": 404, "message": "not found"})
            };
            write_response(&mut stream, "200 OK", &body.to_string()).await;
        }
    });
    MockServer {
        base_url: format!("http://{addr}"),
        handle,
    }
}

fn dead_url() -> String {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    drop(listener);
    url
}

fn write_single_target(file: &Path, repo: &Path) {
    std::fs::write(
        file,
        json!({
            "active_primary": [{
                "category": "test",
                "name": repo.file_name().unwrap().to_string_lossy(),
                "path": repo.to_string_lossy(),
                "scope": "active"
            }],
            "non_git_roots": []
        })
        .to_string(),
    )
    .unwrap();
}

#[tokio::test]
async fn fleet_search_embeds_once_fuses_roots_and_honors_exclusions() {
    let base = TempDir::new().unwrap();
    let cache = base.path().join("cache");
    std::fs::create_dir_all(&cache).unwrap();
    let empty_exclusions = base.path().join("empty-exclusions.json");
    write_empty_exclusions(&empty_exclusions);

    let repo_a = base.path().join("repo-a");
    let repo_b = base.path().join("repo-b");
    let hard = base.path().join("rp-tuning");
    let soft = base.path().join("SillyTavern");
    for repo in [&repo_a, &repo_b, &hard, &soft] {
        write_repo(repo, CONTENT);
        build_lexical(repo, &cache, &empty_exclusions).await;
    }

    let targets = base.path().join("targets.json");
    std::fs::write(
        &targets,
        json!({
            "active_primary": [
                {"category": "test", "name": "repo-a", "path": repo_a.to_string_lossy(), "scope": "active"},
                {"category": "test", "name": "rp-tuning", "path": hard.to_string_lossy(), "scope": "active"},
                {"category": "test", "name": "SillyTavern", "path": soft.to_string_lossy(), "scope": "active"}
            ],
            "non_git_roots": [
                {"kind": "non-git-root", "name": "repo-b", "path": repo_b.to_string_lossy(), "collection_hint": "sindexer"}
            ]
        })
        .to_string(),
    )
    .unwrap();

    let exclusions = base.path().join("exclusions.json");
    write_exclusions(&exclusions, &hard, &soft);
    let usage_log = base.path().join("usage.jsonl");

    let embedding_requests = Arc::new(AtomicUsize::new(0));
    let embedding = spawn_embedding_server(embedding_requests.clone()).await;
    let milvus = spawn_milvus_server(MilvusScript {
        has_collection: true,
        search: json!({
            "code": 0,
            "data": [[{
                "id": chunk_id("src/lib.rs", 1, CONTENT),
                "distance": 0.9,
                "content": CONTENT,
                "metadata": {
                    "relative_path": "src/lib.rs",
                    "start_line": 1,
                    "end_line": 1,
                    "language": "rust"
                }
            }]]
        }),
        stats: json!({"code": 0, "data": {"rowCount": 0}}),
    })
    .await;

    let output = run_cli(
        &[
            "search",
            "--fleet",
            "--targets-file",
            &targets.to_string_lossy(),
            "fleet_marker",
        ],
        &cache,
        &exclusions,
        &[
            ("EMBEDDING_URL", format!("{}/v1", embedding.base_url)),
            ("EMBEDDING_MODEL", "test".to_string()),
            ("EMBEDDING_DIMENSION", "3".to_string()),
            ("MILVUS_URL", milvus.base_url.clone()),
            (
                "SINDEXER_USAGE_LOG",
                usage_log.to_string_lossy().to_string(),
            ),
        ],
    )
    .await;
    assert!(
        output.status.success(),
        "fleet search failed\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let payload = parse_stdout(&output);
    assert_eq!(payload["count"], 2);
    assert_eq!(payload["degraded"], false);
    assert_eq!(payload["backend_errors"], json!([]));
    assert_eq!(payload["roots_searched"], 2);
    assert_eq!(payload["roots_skipped"], 2);
    assert_eq!(payload["roots_skipped_unindexed"], 0);
    assert!(payload["embed_ms"].as_u64().is_some());
    assert!(payload["search_ms"].as_u64().is_some());
    let results = payload["results"].as_array().unwrap();
    let repos = results
        .iter()
        .map(|result| result["repo"].as_str().unwrap())
        .collect::<HashSet<_>>();
    assert_eq!(repos, HashSet::from(["repo-a", "repo-b"]));
    for result in results {
        let repo = result["repo"].as_str().unwrap();
        let expected_root = if repo == "repo-a" { &repo_a } else { &repo_b };
        assert_eq!(
            PathBuf::from(result["root"].as_str().unwrap()),
            *expected_root
        );
        assert_eq!(result["relative_path"], "src/lib.rs");
        assert_eq!(
            result["file_path"],
            expected_root
                .join("src/lib.rs")
                .to_string_lossy()
                .to_string()
        );
        let score = result["score"].as_f64().unwrap();
        // A single list's rank-0 contribution is 1/61; a larger score proves
        // vector and BM25 hits from the same root were fused.
        assert!(score > 1.0 / 61.0, "expected a fused score, got {score}");
    }
    assert_eq!(embedding_requests.load(Ordering::SeqCst), 1);
    let usage_line = std::fs::read_to_string(&usage_log).unwrap();
    let usage_event: Value = serde_json::from_str(usage_line.trim()).unwrap();
    assert_eq!(usage_event["event"], "search");
    assert_eq!(usage_event["repo"], "<fleet>");
    assert_eq!(usage_event["roots_searched"], 2);
    assert_eq!(usage_event["roots_skipped_unindexed"], 0);
    assert_eq!(usage_event["degraded"], false);
    assert_eq!(usage_event["backend_error_count"], 0);
    assert_eq!(usage_event["backend_errors"], json!([]));
    assert_eq!(usage_event["hit_files"], 2);
    assert!(usage_event["hit_file_bytes"].as_u64().unwrap() > 0);
    assert!(usage_event["top_hit_file_bytes"].as_u64().unwrap() > 0);
    assert!(usage_event["embed_ms"].as_u64().is_some());
    assert!(usage_event["search_ms"].as_u64().is_some());
    embedding.abort();
    milvus.abort();
}

#[tokio::test]
async fn fleet_search_embedder_disabled_fails_closed_and_degrades_with_flag() {
    let base = TempDir::new().unwrap();
    let cache = base.path().join("cache");
    std::fs::create_dir_all(&cache).unwrap();
    let exclusions = base.path().join("empty-exclusions.json");
    write_empty_exclusions(&exclusions);
    let repo = base.path().join("repo");
    write_repo(&repo, CONTENT);
    build_lexical(&repo, &cache, &exclusions).await;
    let targets = base.path().join("targets.json");
    write_single_target(&targets, &repo);

    let strict = run_cli(
        &[
            "search",
            "--fleet",
            "--targets-file",
            &targets.to_string_lossy(),
            "fleet_marker",
        ],
        &cache,
        &exclusions,
        &[],
    )
    .await;
    assert_failure_contains(&strict, "embedding backend disabled");

    let degraded = run_cli(
        &[
            "search",
            "--fleet",
            "--allow-degraded",
            "--targets-file",
            &targets.to_string_lossy(),
            "fleet_marker",
        ],
        &cache,
        &exclusions,
        &[],
    )
    .await;
    assert!(
        degraded.status.success(),
        "degraded fleet search failed\nstderr: {}",
        String::from_utf8_lossy(&degraded.stderr)
    );
    let payload = parse_stdout(&degraded);
    assert_eq!(payload["degraded"], true);
    assert_eq!(payload["roots_searched"], 1);
    assert_eq!(payload["roots_skipped"], 0);
    assert!(!payload["backend_errors"].as_array().unwrap().is_empty());
    assert!(payload["backend_errors"]
        .as_array()
        .unwrap()
        .iter()
        .any(|error| error
            .as_str()
            .unwrap()
            .contains("embedding backend disabled")));
    assert!(payload["count"].as_u64().unwrap() >= 1);
}

#[tokio::test]
async fn fleet_search_vector_backend_failure_fails_closed_and_degrades_with_flag() {
    let base = TempDir::new().unwrap();
    let cache = base.path().join("cache");
    std::fs::create_dir_all(&cache).unwrap();
    let exclusions = base.path().join("empty-exclusions.json");
    write_empty_exclusions(&exclusions);
    let repo = base.path().join("repo");
    write_repo(&repo, CONTENT);
    build_lexical(&repo, &cache, &exclusions).await;
    let targets = base.path().join("targets.json");
    write_single_target(&targets, &repo);

    let embedding = spawn_embedding_server(Arc::new(AtomicUsize::new(0))).await;
    let env = vec![
        ("EMBEDDING_URL", format!("{}/v1", embedding.base_url)),
        ("EMBEDDING_MODEL", "test".to_string()),
        ("EMBEDDING_DIMENSION", "3".to_string()),
        ("MILVUS_URL", dead_url()),
    ];
    let strict = run_cli(
        &[
            "search",
            "--fleet",
            "--targets-file",
            &targets.to_string_lossy(),
            "fleet_marker",
        ],
        &cache,
        &exclusions,
        &env,
    )
    .await;
    assert_failure_contains(&strict, "vector has_collection failed");

    let degraded = run_cli(
        &[
            "search",
            "--fleet",
            "--allow-degraded",
            "--targets-file",
            &targets.to_string_lossy(),
            "fleet_marker",
        ],
        &cache,
        &exclusions,
        &env,
    )
    .await;
    assert!(degraded.status.success());
    let payload = parse_stdout(&degraded);
    assert_eq!(payload["degraded"], true);
    assert!(payload["backend_errors"]
        .as_array()
        .unwrap()
        .iter()
        .any(|error| error
            .as_str()
            .unwrap()
            .contains("vector has_collection failed")));
    assert!(payload["count"].as_u64().unwrap() >= 1);
    embedding.abort();
}

#[tokio::test]
async fn fleet_search_embedding_failure_fails_closed_and_degrades_with_flag() {
    let base = TempDir::new().unwrap();
    let cache = base.path().join("cache");
    std::fs::create_dir_all(&cache).unwrap();
    let exclusions = base.path().join("empty-exclusions.json");
    write_empty_exclusions(&exclusions);
    let repo = base.path().join("repo");
    write_repo(&repo, CONTENT);
    build_lexical(&repo, &cache, &exclusions).await;
    let targets = base.path().join("targets.json");
    write_single_target(&targets, &repo);

    let embedding = spawn_embedding_error_server().await;
    let env = vec![
        ("EMBEDDING_URL", format!("{}/v1", embedding.base_url)),
        ("EMBEDDING_MODEL", "test".to_string()),
        ("EMBEDDING_DIMENSION", "3".to_string()),
    ];
    let strict = run_cli(
        &[
            "search",
            "--fleet",
            "--targets-file",
            &targets.to_string_lossy(),
            "fleet_marker",
        ],
        &cache,
        &exclusions,
        &env,
    )
    .await;
    assert_failure_contains(&strict, "embedding backend failed");

    let degraded = run_cli(
        &[
            "search",
            "--fleet",
            "--allow-degraded",
            "--targets-file",
            &targets.to_string_lossy(),
            "fleet_marker",
        ],
        &cache,
        &exclusions,
        &env,
    )
    .await;
    assert!(degraded.status.success());
    let payload = parse_stdout(&degraded);
    assert_eq!(payload["degraded"], true);
    assert!(payload["backend_errors"]
        .as_array()
        .unwrap()
        .iter()
        .any(|error| error.as_str().unwrap().contains("embedding backend failed")));
    assert_eq!(payload["roots_searched"], 1);
    assert!(payload["count"].as_u64().unwrap() >= 1);
    embedding.abort();
}

#[tokio::test]
async fn fleet_search_lexical_backend_error_fails_closed_and_degrades_with_flag() {
    let base = TempDir::new().unwrap();
    let cache = base.path().join("cache");
    std::fs::create_dir_all(&cache).unwrap();
    let exclusions = base.path().join("empty-exclusions.json");
    write_empty_exclusions(&exclusions);
    let repo = base.path().join("repo");
    write_repo(&repo, CONTENT);
    // Make the lexical index exist but unreadable so Tantivy open fails; a
    // merely absent index would be "unindexed", not a backend error.
    let lexical_dir = lexical_cache_dir(&cache, &repo);
    std::fs::create_dir_all(&lexical_dir).unwrap();
    std::fs::write(lexical_dir.join("meta.json"), "not-json").unwrap();
    let targets = base.path().join("targets.json");
    write_single_target(&targets, &repo);

    let embedding = spawn_embedding_server(Arc::new(AtomicUsize::new(0))).await;
    let milvus = spawn_milvus_server(MilvusScript {
        has_collection: true,
        search: json!({
            "code": 0,
            "data": [[{
                "id": "vector-only-1",
                "distance": 0.8,
                "content": "pub fn vector_only() {}",
                "metadata": {
                    "relative_path": "src/lib.rs",
                    "start_line": 1,
                    "end_line": 1,
                    "language": "rust"
                }
            }]]
        }),
        stats: json!({"code": 0, "data": {"rowCount": 0}}),
    })
    .await;
    let env = vec![
        ("EMBEDDING_URL", format!("{}/v1", embedding.base_url)),
        ("EMBEDDING_MODEL", "test".to_string()),
        ("EMBEDDING_DIMENSION", "3".to_string()),
        ("MILVUS_URL", milvus.base_url.clone()),
    ];
    let strict = run_cli(
        &[
            "search",
            "--fleet",
            "--targets-file",
            &targets.to_string_lossy(),
            "vector_only",
        ],
        &cache,
        &exclusions,
        &env,
    )
    .await;
    assert_failure_contains(&strict, "lexical search failed");

    let degraded = run_cli(
        &[
            "search",
            "--fleet",
            "--allow-degraded",
            "--targets-file",
            &targets.to_string_lossy(),
            "vector_only",
        ],
        &cache,
        &exclusions,
        &env,
    )
    .await;
    assert!(degraded.status.success());
    let payload = parse_stdout(&degraded);
    assert_eq!(payload["degraded"], true);
    assert!(payload["backend_errors"]
        .as_array()
        .unwrap()
        .iter()
        .any(|error| error.as_str().unwrap().contains("lexical search failed")));
    assert_eq!(payload["count"], 1);
    assert_eq!(payload["results"][0]["repo"], "repo");
    embedding.abort();
    milvus.abort();
}

#[tokio::test]
async fn single_repo_search_lexical_missing_fails_closed_and_degrades_with_flag() {
    let base = TempDir::new().unwrap();
    let cache = base.path().join("cache");
    std::fs::create_dir_all(&cache).unwrap();
    let exclusions = base.path().join("empty-exclusions.json");
    write_empty_exclusions(&exclusions);
    let repo = base.path().join("repo");
    write_repo(&repo, CONTENT);

    let embedding = spawn_embedding_server(Arc::new(AtomicUsize::new(0))).await;
    let milvus = spawn_milvus_server(MilvusScript {
        has_collection: true,
        search: json!({
            "code": 0,
            "data": [[{
                "id": "vector-only-1",
                "distance": 0.8,
                "content": CONTENT,
                "metadata": {
                    "file_path": repo.join("src/lib.rs").to_string_lossy(),
                    "relative_path": "src/lib.rs",
                    "start_line": 1,
                    "end_line": 1,
                    "language": "rust"
                }
            }]]
        }),
        stats: json!({"code": 0, "data": {"rowCount": 0}}),
    })
    .await;
    let env = vec![
        ("EMBEDDING_URL", format!("{}/v1", embedding.base_url)),
        ("EMBEDDING_MODEL", "test".to_string()),
        ("EMBEDDING_DIMENSION", "3".to_string()),
        ("MILVUS_URL", milvus.base_url.clone()),
    ];
    let repo_arg = repo.to_string_lossy().into_owned();
    let strict = run_cli(
        &["search", &repo_arg, "fleet_marker"],
        &cache,
        &exclusions,
        &env,
    )
    .await;
    assert_failure_contains(&strict, "lexical backend disabled");

    let degraded = run_cli(
        &["search", "--allow-degraded", &repo_arg, "fleet_marker"],
        &cache,
        &exclusions,
        &env,
    )
    .await;
    assert!(degraded.status.success());
    let payload = parse_stdout(&degraded);
    assert_eq!(payload["degraded"], true);
    assert_eq!(payload["count"], 1);
    assert!(!payload["backend_errors"].as_array().unwrap().is_empty());
    assert_eq!(payload["results"][0]["relative_path"], "src/lib.rs");
    embedding.abort();
    milvus.abort();
}

#[tokio::test]
async fn fleet_search_zero_roots_survive_fails_even_with_allow_degraded() {
    let base = TempDir::new().unwrap();
    let cache = base.path().join("cache");
    std::fs::create_dir_all(&cache).unwrap();
    let exclusions = base.path().join("empty-exclusions.json");
    write_empty_exclusions(&exclusions);
    let repo = base.path().join("repo");
    write_repo(&repo, CONTENT);
    let targets = base.path().join("targets.json");
    write_single_target(&targets, &repo);

    let embedding = spawn_embedding_server(Arc::new(AtomicUsize::new(0))).await;
    let milvus = spawn_milvus_server(MilvusScript {
        has_collection: false,
        search: json!({"code": 0, "data": []}),
        stats: json!({"code": 0, "data": {"rowCount": 0}}),
    })
    .await;
    let output = run_cli(
        &[
            "search",
            "--fleet",
            "--allow-degraded",
            "--targets-file",
            &targets.to_string_lossy(),
            "fleet_marker",
        ],
        &cache,
        &exclusions,
        &[
            ("EMBEDDING_URL", format!("{}/v1", embedding.base_url)),
            ("EMBEDDING_MODEL", "test".to_string()),
            ("EMBEDDING_DIMENSION", "3".to_string()),
            ("MILVUS_URL", milvus.base_url.clone()),
        ],
    )
    .await;
    assert_failure_contains(&output, "no fleet roots had an indexed backend");
    embedding.abort();
    milvus.abort();
}

#[tokio::test]
async fn fleet_search_include_roots_fail_closed_for_hard_and_warn_for_soft() {
    let base = TempDir::new().unwrap();
    let cache = base.path().join("cache");
    std::fs::create_dir_all(&cache).unwrap();
    let empty_exclusions = base.path().join("empty-exclusions.json");
    write_empty_exclusions(&empty_exclusions);
    let hard = base.path().join("hard");
    let soft = base.path().join("soft");
    let extra = base.path().join("extra");
    for repo in [&hard, &soft, &extra] {
        write_repo(repo, CONTENT);
    }
    for repo in [&soft, &extra] {
        build_lexical(repo, &cache, &empty_exclusions).await;
    }
    let targets = base.path().join("targets.json");
    write_empty_targets(&targets);
    let exclusions = base.path().join("exclusions.json");
    write_exclusions(&exclusions, &hard, &soft);

    let hard_output = run_cli(
        &[
            "search",
            "--fleet",
            "--targets-file",
            &targets.to_string_lossy(),
            "--include-root",
            &hard.to_string_lossy(),
            "fleet_marker",
        ],
        &cache,
        &exclusions,
        &[],
    )
    .await;
    assert_failure_contains(&hard_output, "hard-excluded");

    let embedding_requests = Arc::new(AtomicUsize::new(0));
    let embedding = spawn_embedding_server(embedding_requests.clone()).await;
    let milvus = spawn_milvus_server(MilvusScript {
        has_collection: false,
        search: json!({"code": 0, "data": []}),
        stats: json!({"code": 0, "data": {"rowCount": 0}}),
    })
    .await;
    let output = run_cli(
        &[
            "search",
            "--fleet",
            "--targets-file",
            &targets.to_string_lossy(),
            "--include-root",
            &soft.to_string_lossy(),
            "--include-root",
            &extra.to_string_lossy(),
            "fleet_marker",
        ],
        &cache,
        &exclusions,
        &[
            ("EMBEDDING_URL", format!("{}/v1", embedding.base_url)),
            ("EMBEDDING_MODEL", "test".to_string()),
            ("EMBEDDING_DIMENSION", "3".to_string()),
            ("MILVUS_URL", milvus.base_url.clone()),
        ],
    )
    .await;
    assert!(
        output.status.success(),
        "soft/extra include search failed\nstderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stderr).contains("soft-excluded"));
    let payload = parse_stdout(&output);
    assert_eq!(payload["degraded"], false);
    assert_eq!(payload["roots_searched"], 2);
    assert_eq!(payload["roots_skipped"], 0);
    assert_eq!(payload["count"], 2);
    let repos = payload["results"]
        .as_array()
        .unwrap()
        .iter()
        .map(|result| result["repo"].as_str().unwrap())
        .collect::<HashSet<_>>();
    assert_eq!(repos, HashSet::from(["soft", "extra"]));
    assert_eq!(embedding_requests.load(Ordering::SeqCst), 1);
    embedding.abort();
    milvus.abort();
}
