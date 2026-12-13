//! AST-based code chunk extraction.
//!
//! Walks tree-sitter AST to extract semantically meaningful code chunks
//! (functions, classes, methods, etc.) for embedding and indexing.

use std::path::Path;

use sha2::{Digest, Sha256};
use tree_sitter::{Node, Tree};

use crate::types::CodeChunk;

/// Extract code chunks from a parsed AST.
///
/// Walks the AST looking for nodes matching `node_types` and extracts
/// their source text as chunks. Handles nested structures by avoiding duplicate
/// extraction of child nodes that are themselves splittable types.
///
/// # Arguments
///
/// * `tree` - The parsed tree-sitter AST
/// * `source` - The original source code text
/// * `node_types` - Node type names to extract (e.g., "function_definition", "class_definition")
/// * `file_path` - Absolute path to the source file
/// * `relative_path` - Path relative to repository root
/// * `language` - Programming language identifier
///
/// # Returns
///
/// A vector of `CodeChunk` instances, each representing a matched AST node.
pub fn extract_chunks(
    tree: &Tree,
    source: &str,
    node_types: &[&str],
    file_path: &Path,
    relative_path: &str,
    language: &str,
) -> Vec<CodeChunk> {
    let mut chunks = Vec::new();
    let root = tree.root_node();
    let mut ctx = ExtractionContext {
        source,
        node_types,
        file_path,
        relative_path,
        language,
        chunks: &mut chunks,
    };

    extract_chunks_walk(root, &mut ctx, false);

    chunks
}

struct ExtractionContext<'a> {
    source: &'a str,
    node_types: &'a [&'a str],
    file_path: &'a Path,
    relative_path: &'a str,
    language: &'a str,
    chunks: &'a mut Vec<CodeChunk>,
}

/// Walk the AST in pre-order and extract chunks for matching node types.
///
/// The `inside_splittable` flag prevents extracting nested splittable nodes
/// as separate top-level chunks when they're already part of a parent chunk.
/// For example, methods inside a class are extracted as part of the class,
/// not as separate chunks (unless the class is too large and needs splitting).
///
/// Pending nodes live on the heap, not the call stack. A parse tree is as deep
/// as its source nests, and a generated header can nest hundreds of thousands
/// of levels. One stack frame per level overflowed the worker thread's 2 MiB
/// stack and aborted the whole indexer while indexing a checkout that vendors
/// FFmpeg.
fn extract_chunks_walk(root: Node, ctx: &mut ExtractionContext<'_>, root_inside: bool) {
    let mut pending = vec![(root, root_inside)];
    while let Some((node, inside_splittable)) = pending.pop() {
        let is_splittable = ctx.node_types.contains(&node.kind());

        let child_inside = if is_splittable && !inside_splittable {
            // Extract this node as a chunk.
            if let Some(chunk) = node_to_chunk(
                node,
                ctx.source,
                ctx.file_path,
                ctx.relative_path,
                ctx.language,
            ) {
                ctx.chunks.push(chunk);
            }
            // Children are inside a splittable node; nested splittable types
            // are still visited, but not extracted again.
            true
        } else {
            // Not a splittable node, or already inside one.
            inside_splittable
        };

        // Children are pushed in reverse so they pop in document order.
        let children: Vec<Node> = node.children(&mut node.walk()).collect();
        pending.extend(
            children
                .into_iter()
                .rev()
                .map(|child| (child, child_inside)),
        );
    }
}

/// Convert a tree-sitter node to a CodeChunk.
///
/// Extracts source text and position information from the node.
/// Returns None if the node has no content or positions are invalid.
fn node_to_chunk(
    node: Node,
    source: &str,
    file_path: &Path,
    relative_path: &str,
    language: &str,
) -> Option<CodeChunk> {
    let start_byte = node.start_byte();
    let end_byte = node.end_byte();

    // Validate byte range
    if start_byte >= end_byte || end_byte > source.len() {
        return None;
    }

    let content = source.get(start_byte..end_byte)?;

    // Skip empty or whitespace-only chunks
    if content.trim().is_empty() {
        return None;
    }

    // tree-sitter uses 0-indexed lines, we want 1-indexed
    let start_line = node.start_position().row as u32 + 1;
    let end_line = node.end_position().row as u32 + 1;

    let id = generate_chunk_id(relative_path, start_line, content);

    Some(CodeChunk {
        id,
        content: content.to_string(),
        file_path: file_path.to_path_buf(),
        relative_path: relative_path.to_string(),
        start_line,
        end_line,
        language: language.to_string(),
    })
}

/// Generate a unique chunk ID using SHA-256 hash.
///
/// The ID is derived from the relative path, start line, and content,
/// ensuring stability across runs for the same chunk.
fn generate_chunk_id(relative_path: &str, start_line: u32, content: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(relative_path.as_bytes());
    hasher.update(start_line.to_le_bytes());
    hasher.update(content.as_bytes());
    let result = hasher.finalize();
    hex::encode(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_rust(source: &str) -> Tree {
        let mut parser = tree_sitter::Parser::new();
        parser
            .set_language(&tree_sitter_rust::LANGUAGE.into())
            .expect("Failed to set Rust language");
        parser.parse(source, None).expect("Failed to parse")
    }

    #[test]
    fn test_extract_function() {
        let source = r#"
fn hello() {
    println!("Hello, world!");
}

fn goodbye() {
    println!("Goodbye!");
}
"#;
        let tree = parse_rust(source);
        let chunks = extract_chunks(
            &tree,
            source,
            &["function_item"],
            Path::new("/test/file.rs"),
            "file.rs",
            "rust",
        );

        assert_eq!(chunks.len(), 2);
        assert!(chunks[0].content.contains("hello"));
        assert!(chunks[1].content.contains("goodbye"));
        assert_eq!(chunks[0].start_line, 2);
        assert_eq!(chunks[0].end_line, 4);
    }

    #[test]
    fn test_extract_impl_block() {
        let source = r#"
struct Foo;

impl Foo {
    fn new() -> Self {
        Foo
    }

    fn method(&self) {
        // do something
    }
}
"#;
        let tree = parse_rust(source);

        // Extract only impl blocks, not individual methods
        let chunks = extract_chunks(
            &tree,
            source,
            &["impl_item"],
            Path::new("/test/file.rs"),
            "file.rs",
            "rust",
        );

        assert_eq!(chunks.len(), 1);
        assert!(chunks[0].content.contains("impl Foo"));
        assert!(chunks[0].content.contains("fn new"));
        assert!(chunks[0].content.contains("fn method"));
    }

    #[test]
    fn test_chunk_id_stability() {
        let id1 = generate_chunk_id("src/main.rs", 10, "fn main() {}");
        let id2 = generate_chunk_id("src/main.rs", 10, "fn main() {}");
        let id3 = generate_chunk_id("src/main.rs", 11, "fn main() {}");

        assert_eq!(id1, id2);
        assert_ne!(id1, id3);
    }

    #[test]
    fn test_chunk_id_format() {
        let id = generate_chunk_id("test.rs", 1, "content");
        // SHA-256 produces 64 hex characters
        assert_eq!(id.len(), 64);
        assert!(id.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn test_empty_source() {
        let source = "";
        let tree = parse_rust(source);
        let chunks = extract_chunks(
            &tree,
            source,
            &["function_item"],
            Path::new("/test/file.rs"),
            "file.rs",
            "rust",
        );

        assert!(chunks.is_empty());
    }

    #[test]
    fn test_no_matching_nodes() {
        let source = "const X: i32 = 42;";
        let tree = parse_rust(source);
        let chunks = extract_chunks(
            &tree,
            source,
            &["function_item"],
            Path::new("/test/file.rs"),
            "file.rs",
            "rust",
        );

        assert!(chunks.is_empty());
    }
}

#[cfg(test)]
mod walk_tests {
    use super::*;

    /// A generated header can nest expressions far deeper than any call stack
    /// holds frames: indexing a checkout that vendors FFmpeg aborted with a
    /// stack overflow in this walk. The walk must not depend on stack depth.
    #[test]
    fn a_parse_tree_of_any_depth_is_walked_without_recursing() {
        let depth = 300_000;
        let mut source = String::from("int deep = ");
        source.push_str(&"(".repeat(depth));
        source.push('1');
        source.push_str(&")".repeat(depth));
        source.push_str(";\n");

        let mut parser = tree_sitter::Parser::new();
        parser
            .set_language(&tree_sitter_c::LANGUAGE.into())
            .expect("load the C grammar");
        let tree = parser
            .parse(&source, None)
            .expect("parse the nested source");
        // Measured iteratively, so the check itself cannot overflow.
        let tree_depth = {
            let mut stack = vec![(tree.root_node(), 0usize)];
            let mut max = 0;
            while let Some((node, depth)) = stack.pop() {
                max = max.max(depth);
                let mut cursor = node.walk();
                for child in node.children(&mut cursor) {
                    stack.push((child, depth + 1));
                }
            }
            max
        };
        assert!(
            tree_depth > 200_000,
            "the fixture must be deep enough to overflow a per-level walk, depth {tree_depth}"
        );

        // A stack a tenth of the default: a per-level recursive walk cannot fit.
        let walked = std::thread::Builder::new()
            .stack_size(256 * 1024)
            .spawn(move || {
                extract_chunks(
                    &tree,
                    &source,
                    &["function_definition", "declaration"],
                    Path::new("/repo/deep.c"),
                    "deep.c",
                    "c",
                )
                .len()
            })
            .expect("spawn the small-stack thread")
            .join();
        assert!(walked.is_ok(), "the walk overflowed a 256 KiB stack");
    }

    /// The walk keeps its order and its rules: a splittable node is one chunk,
    /// and splittable nodes inside it are not extracted again.
    #[test]
    fn a_nested_splittable_node_is_extracted_once_in_document_order() {
        let source = "def outer():\n    def inner():\n        return 1\n    return inner\n\ndef later():\n    return 2\n";
        let mut parser = tree_sitter::Parser::new();
        parser
            .set_language(&tree_sitter_python::LANGUAGE.into())
            .expect("load the Python grammar");
        let tree = parser.parse(source, None).expect("parse");
        let chunks = extract_chunks(
            &tree,
            source,
            &["function_definition"],
            Path::new("/repo/nested.py"),
            "nested.py",
            "python",
        );
        let texts: Vec<&str> = chunks.iter().map(|chunk| chunk.content.as_str()).collect();
        assert_eq!(
            texts,
            vec![
                "def outer():\n    def inner():\n        return 1\n    return inner",
                "def later():\n    return 2",
            ]
        );
    }
}
