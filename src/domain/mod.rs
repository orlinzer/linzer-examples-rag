pub mod chunker;
pub mod pii;
pub mod rrf;
pub mod service;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Unique identifier for an ingested document.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DocumentId(pub String);

/// Unique identifier for an indexed text chunk.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ChunkId(pub String);

/// Metadata associated with an uploaded document.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DocumentMetadata {
    pub filename: String,
    pub namespace: String,
    pub content_hash: String,
}

/// Output of a [`crate::ports::DocumentParser`] implementation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedDocument {
    pub filename: String,
    pub content: String,
    pub page_count: Option<u32>,
}

/// A single text chunk extracted from a document prior to embedding.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DocumentChunk {
    pub id: ChunkId,
    pub document_id: DocumentId,
    pub chunk_index: usize,
    pub page_number: Option<u32>,
    pub namespace: String,
    pub content: String,
}

/// A text chunk paired with its dense vector representation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmbeddedChunk {
    pub chunk: DocumentChunk,
    pub embedding: Vec<f32>,
}

/// Search hit returned from hybrid retrieval and optional reranking.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetrievedChunk {
    pub chunk: DocumentChunk,
    pub score: f32,
}

/// Inline citation returned alongside grounded answers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Citation {
    pub document_id: DocumentId,
    pub chunk_id: ChunkId,
    pub page_number: Option<u32>,
}

/// Summary returned after document ingestion.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IngestResponse {
    pub document_id: DocumentId,
    pub filename: String,
    pub namespace: String,
    pub content_hash: String,
    pub deduplicated: bool,
    pub chunks_indexed: usize,
    pub pii_redactions: usize,
}

/// User question payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueryRequest {
    pub question: String,
    pub namespace: Option<String>,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
}

const fn default_top_k() -> usize {
    5
}

/// Grounded answer payload returned by [`crate::ports::LlmProvider`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueryResponse {
    pub answer: String,
    pub citations: Vec<Citation>,
    pub refused: bool,
}

/// Domain and port error types for the RAG microservice.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum RagError {
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),

    #[error("invalid request: {0}")]
    InvalidRequest(String),

    #[error("unsupported media type or extension: {0}")]
    UnsupportedDocument(String),

    #[error("document parsing failed: {0}")]
    ParseError(String),

    #[error("embedding provider error: {0}")]
    EmbeddingError(String),

    #[error("vector store error: {0}")]
    VectorStoreError(String),

    #[error("reranker error: {0}")]
    RerankerError(String),

    #[error("llm provider error: {0}")]
    LlmError(String),
}
