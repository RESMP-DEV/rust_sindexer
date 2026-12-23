pub mod api;
pub mod cli;
pub mod config;
pub mod embedding;
pub mod exclusions;
pub mod fleet;
pub mod lexical;
pub mod mcp;
pub mod overview;
pub mod splitter;
pub mod types;
pub mod usage;
pub mod vectordb;
pub mod walker;

pub use api::{SearchOutcome, Sindexer};
