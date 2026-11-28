use std::collections::HashMap;
use std::sync::RwLock;

use crate::domain::{
    Citation, DocumentId, EmbeddedChunk, ParsedDocument, QueryResponse, RagError, RetrievedChunk,
};
use crate::ports::{
    BoxFuture, DocumentParser, EmbeddingProvider, LlmProvider, Reranker, VectorStore,
};

/// Pure-Rust parser for UTF-8 Markdown and plain-text documents.
#[derive(Debug, Default, Clone, Copy)]
pub struct PlainTextDocumentParser;

impl DocumentParser for PlainTextDocumentParser {
    fn supported_extensions(&self) -> &'static [&'static str] {
        &["txt", "md", "markdown"]
    }

    fn parse(&self, filename: &str, bytes: &[u8]) -> Result<ParsedDocument, RagError> {
        let content = std::str::from_utf8(bytes)
            .map_err(|err| RagError::ParseError(format!("invalid UTF-8 in '{filename}': {err}")))?
            .to_string();

        Ok(ParsedDocument {
            filename: filename.to_string(),
            content,
            page_count: Some(1),
        })
    }
}

/// Deterministic mock embedder for CI-safe unit tests and retrieval evaluation.
#[derive(Debug, Clone)]
pub struct DeterministicMockEmbedder {
    dimension: usize,
}

impl DeterministicMockEmbedder {
    #[must_use]
    pub const fn new(dimension: usize) -> Self {
        Self { dimension }
    }

    #[allow(clippy::cast_precision_loss)]
    fn embed_one(&self, text: &str) -> Vec<f32> {
        let mut vector = vec![0.0_f32; self.dimension];
        for (idx, byte) in text.bytes().enumerate() {
            let bucket = (usize::from(byte).wrapping_mul(31).wrapping_add(idx)) % self.dimension;
            vector[bucket] += 1.0;
        }
        let norm = vector.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > 0.0 {
            for v in &mut vector {
                *v /= norm;
            }
        }
        vector
    }
}

impl EmbeddingProvider for DeterministicMockEmbedder {
    fn dimension(&self) -> usize {
        self.dimension
    }

    fn embed_batch<'a>(
        &'a self,
        texts: &'a [String],
    ) -> BoxFuture<'a, Result<Vec<Vec<f32>>, RagError>> {
        Box::pin(async move { Ok(texts.iter().map(|t| self.embed_one(t)).collect()) })
    }
}

/// Pass-through reranker used as the `v1` default alongside hybrid RRF retrieval.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoOpReranker;

impl Reranker for NoOpReranker {
    fn rerank<'a>(
        &'a self,
        _query: &'a str,
        mut candidates: Vec<RetrievedChunk>,
        top_k: usize,
    ) -> BoxFuture<'a, Result<Vec<RetrievedChunk>, RagError>> {
        Box::pin(async move {
            candidates.truncate(top_k);
            Ok(candidates)
        })
    }
}

/// Deterministic mock LLM provider for CI-safe testing and walking-skeleton wiring.
#[derive(Debug, Default, Clone, Copy)]
pub struct MockLlmProvider;

impl LlmProvider for MockLlmProvider {
    fn generate<'a>(
        &'a self,
        question: &'a str,
        context: &'a [RetrievedChunk],
    ) -> BoxFuture<'a, Result<QueryResponse, RagError>> {
        Box::pin(async move {
            if context.is_empty() {
                return Ok(QueryResponse {
                    answer: "Insufficient grounded context to answer this question.".to_string(),
                    citations: Vec::new(),
                    refused: true,
                });
            }

            let citations = context
                .iter()
                .map(|item| Citation {
                    document_id: item.chunk.document_id.clone(),
                    chunk_id: item.chunk.id.clone(),
                    page_number: item.chunk.page_number,
                })
                .collect();

            Ok(QueryResponse {
                answer: format!(
                    "Grounded response for '{question}' based on {} chunk(s).",
                    context.len()
                ),
                citations,
                refused: false,
            })
        })
    }
}

/// Lightweight in-memory [`VectorStore`] used for M1 walking-skeleton readiness checks and CI tests.
#[derive(Debug, Default)]
pub struct InMemoryVectorStore {
    chunks: RwLock<HashMap<String, EmbeddedChunk>>,
}

impl InMemoryVectorStore {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl VectorStore for InMemoryVectorStore {
    fn upsert_chunks<'a>(
        &'a self,
        chunks: &'a [EmbeddedChunk],
    ) -> BoxFuture<'a, Result<(), RagError>> {
        Box::pin(async move {
            let mut guard = self
                .chunks
                .write()
                .map_err(|err| RagError::VectorStoreError(err.to_string()))?;
            for item in chunks {
                guard.insert(item.chunk.id.0.clone(), item.clone());
            }
            Ok(())
        })
    }

    fn hybrid_search<'a>(
        &'a self,
        _query_text: &'a str,
        query_embedding: &'a [f32],
        namespace: Option<&'a str>,
        top_k: usize,
    ) -> BoxFuture<'a, Result<Vec<RetrievedChunk>, RagError>> {
        Box::pin(async move {
            let guard = self
                .chunks
                .read()
                .map_err(|err| RagError::VectorStoreError(err.to_string()))?;
            let mut scored: Vec<RetrievedChunk> = guard
                .values()
                .filter(|item| namespace.is_none_or(|ns| item.chunk.namespace == ns))
                .map(|item| {
                    let dot = item
                        .embedding
                        .iter()
                        .zip(query_embedding.iter())
                        .map(|(a, b)| a * b)
                        .sum::<f32>();
                    RetrievedChunk {
                        chunk: item.chunk.clone(),
                        score: dot,
                    }
                })
                .collect();
            scored.sort_by(|a, b| b.score.total_cmp(&a.score));
            scored.truncate(top_k);
            Ok(scored)
        })
    }

    fn delete_document<'a>(&'a self, id: &'a DocumentId) -> BoxFuture<'a, Result<(), RagError>> {
        Box::pin(async move {
            let mut guard = self
                .chunks
                .write()
                .map_err(|err| RagError::VectorStoreError(err.to_string()))?;
            guard.retain(|_, item| item.chunk.document_id != *id);
            Ok(())
        })
    }

    fn health_check(&self) -> BoxFuture<'_, Result<(), RagError>> {
        Box::pin(async move { Ok(()) })
    }
}
