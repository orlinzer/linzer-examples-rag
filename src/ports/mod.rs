use std::future::Future;
use std::pin::Pin;

use crate::domain::{
    DocumentId, DocumentMetadata, EmbeddedChunk, ParsedDocument, QueryResponse, RagError,
    RetrievedChunk,
};

/// Object-safe boxed future alias used across hexagonal port traits so adapters can be
/// injected dynamically (`Arc<dyn Trait>`) without extra procedural macro dependencies.
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Pluggable document extraction boundary.
///
/// - `v1` default: pure-Rust Markdown, TXT, and digital PDF parsers
/// - `v2+` roadmap: Docling / Apache Tika extraction sidecar for OCR & complex tables
pub trait DocumentParser: Send + Sync {
    fn supported_extensions(&self) -> &'static [&'static str];
    fn parse(&self, filename: &str, bytes: &[u8]) -> Result<ParsedDocument, RagError>;
}

/// Pluggable dense embedding generation boundary.
///
/// - `v1` default: `OpenAI`-compatible Ollama client (`nomic-embed-text`, 768d) + CI mock
/// - `v2+` roadmap: `HuggingFace` TEI (`text-embeddings-inference`) service (`--profile tei`)
pub trait EmbeddingProvider: Send + Sync {
    fn dimension(&self) -> usize;
    fn embed_batch<'a>(
        &'a self,
        texts: &'a [String],
    ) -> BoxFuture<'a, Result<Vec<Vec<f32>>, RagError>>;
}

/// Pluggable hybrid vector + full-text storage boundary.
///
/// - `v1` default: `PostgreSQL` + `pgvector` (`VECTOR(768)` + `tsvector` RRF)
/// - `v2+` roadmap: Milvus or Qdrant adapters (`--profile milvus` / `--profile qdrant`)
pub trait VectorStore: Send + Sync {
    fn find_by_content_hash<'a>(
        &'a self,
        content_hash: &'a str,
    ) -> BoxFuture<'a, Result<Option<DocumentId>, RagError>>;

    fn upsert_document<'a>(
        &'a self,
        id: &'a DocumentId,
        metadata: &'a DocumentMetadata,
        chunks: &'a [EmbeddedChunk],
    ) -> BoxFuture<'a, Result<(), RagError>>;

    fn hybrid_search<'a>(
        &'a self,
        query_text: &'a str,
        query_embedding: &'a [f32],
        namespace: Option<&'a str>,
        top_k: usize,
    ) -> BoxFuture<'a, Result<Vec<RetrievedChunk>, RagError>>;

    fn delete_document<'a>(&'a self, id: &'a DocumentId) -> BoxFuture<'a, Result<bool, RagError>>;

    fn health_check(&self) -> BoxFuture<'_, Result<(), RagError>>;
}

/// Pluggable post-retrieval reranking boundary.
///
/// - `v1` default: `NoOpReranker` (preserves hybrid RRF order)
/// - `v2+` roadmap: `HuggingFace` TEI / Cross-Encoder reranker
pub trait Reranker: Send + Sync {
    fn rerank<'a>(
        &'a self,
        query: &'a str,
        candidates: Vec<RetrievedChunk>,
        top_k: usize,
    ) -> BoxFuture<'a, Result<Vec<RetrievedChunk>, RagError>>;
}

/// Pluggable grounded LLM generation boundary.
///
/// - `v1` default: `OpenAI`-compatible Ollama client (`qwen2.5:1.5b`) + CI mock
/// - `v2+` roadmap: vLLM GPU serving profile (`--profile vllm`, zero code change)
pub trait LlmProvider: Send + Sync {
    fn generate<'a>(
        &'a self,
        question: &'a str,
        context: &'a [RetrievedChunk],
    ) -> BoxFuture<'a, Result<QueryResponse, RagError>>;
}
