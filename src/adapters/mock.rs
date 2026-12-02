use std::collections::{HashMap, HashSet};
use std::sync::RwLock;

use crate::domain::rrf::{DEFAULT_RRF_K, fuse_rrf};
use crate::domain::{
    Citation, DocumentChunk, DocumentId, DocumentMetadata, EmbeddedChunk, QueryResponse, RagError,
    RetrievedChunk,
};
use crate::ports::{BoxFuture, EmbeddingProvider, LlmProvider, Reranker, VectorStore};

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
        for token in tokenize(text) {
            let mut hash: usize = 5381;
            for byte in token.bytes() {
                hash = hash.wrapping_mul(33).wrapping_add(usize::from(byte));
            }
            let bucket = hash % self.dimension;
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

/// Deterministic mock LLM provider for CI-safe testing and local no-Ollama runs.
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

            let citations: Vec<Citation> = context
                .iter()
                .map(|item| Citation {
                    document_id: item.chunk.document_id.clone(),
                    chunk_id: item.chunk.id.clone(),
                    page_number: item.chunk.page_number,
                })
                .collect();

            let lead = &context[0].chunk;
            let excerpt: String = lead.content.chars().take(180).collect();
            let citation_tag = format!("[{}, chunk {}]", lead.document_id.0, lead.chunk_index);

            Ok(QueryResponse {
                answer: format!(
                    "Based on local documents for '{question}': {excerpt} {citation_tag}"
                ),
                citations,
                refused: false,
            })
        })
    }
}

#[derive(Debug, Default)]
struct MemoryIndex {
    documents: HashMap<String, DocumentMetadata>,
    hash_to_doc: HashMap<String, DocumentId>,
    chunks: HashMap<String, EmbeddedChunk>,
}

/// In-memory hybrid vector + lexical RRF [`VectorStore`] used for CI tests and zero-infra local runs.
#[derive(Debug, Default)]
pub struct InMemoryVectorStore {
    inner: RwLock<MemoryIndex>,
}

impl InMemoryVectorStore {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl VectorStore for InMemoryVectorStore {
    fn find_by_content_hash<'a>(
        &'a self,
        content_hash: &'a str,
    ) -> BoxFuture<'a, Result<Option<DocumentId>, RagError>> {
        Box::pin(async move {
            let guard = self
                .inner
                .read()
                .map_err(|err| RagError::VectorStoreError(err.to_string()))?;
            Ok(guard.hash_to_doc.get(content_hash).cloned())
        })
    }

    fn upsert_document<'a>(
        &'a self,
        id: &'a DocumentId,
        metadata: &'a DocumentMetadata,
        chunks: &'a [EmbeddedChunk],
    ) -> BoxFuture<'a, Result<(), RagError>> {
        Box::pin(async move {
            let mut guard = self
                .inner
                .write()
                .map_err(|err| RagError::VectorStoreError(err.to_string()))?;
            guard.documents.insert(id.0.clone(), metadata.clone());
            guard
                .hash_to_doc
                .insert(metadata.content_hash.clone(), id.clone());
            for item in chunks {
                guard.chunks.insert(item.chunk.id.0.clone(), item.clone());
            }
            Ok(())
        })
    }

    fn hybrid_search<'a>(
        &'a self,
        query_text: &'a str,
        query_embedding: &'a [f32],
        namespace: Option<&'a str>,
        top_k: usize,
    ) -> BoxFuture<'a, Result<Vec<RetrievedChunk>, RagError>> {
        Box::pin(async move {
            let guard = self
                .inner
                .read()
                .map_err(|err| RagError::VectorStoreError(err.to_string()))?;

            let filtered: Vec<&EmbeddedChunk> = guard
                .chunks
                .values()
                .filter(|item| namespace.is_none_or(|ns| item.chunk.namespace == ns))
                .collect();

            let mut vec_scored: Vec<(DocumentChunk, f32)> = filtered
                .iter()
                .map(|item| {
                    let dot = item
                        .embedding
                        .iter()
                        .zip(query_embedding.iter())
                        .map(|(a, b)| a * b)
                        .sum::<f32>();
                    (item.chunk.clone(), dot)
                })
                .filter(|(_, score)| *score >= 0.15)
                .collect();
            vec_scored.sort_by(|a, b| b.1.total_cmp(&a.1));
            let vec_ranked: Vec<DocumentChunk> = vec_scored.into_iter().map(|(c, _)| c).collect();

            let query_terms: HashSet<String> = tokenize(query_text).into_iter().collect();
            let mut lex_scored: Vec<(DocumentChunk, usize)> = filtered
                .iter()
                .map(|item| {
                    let overlap = tokenize(&item.chunk.content)
                        .into_iter()
                        .filter(|term| query_terms.contains(term))
                        .count();
                    (item.chunk.clone(), overlap)
                })
                .filter(|(_, overlap)| *overlap > 0)
                .collect();
            lex_scored.sort_by_key(|b| std::cmp::Reverse(b.1));
            let lex_ranked: Vec<DocumentChunk> = lex_scored.into_iter().map(|(c, _)| c).collect();

            Ok(fuse_rrf(&vec_ranked, &lex_ranked, DEFAULT_RRF_K, top_k))
        })
    }

    fn delete_document<'a>(&'a self, id: &'a DocumentId) -> BoxFuture<'a, Result<bool, RagError>> {
        Box::pin(async move {
            let mut guard = self
                .inner
                .write()
                .map_err(|err| RagError::VectorStoreError(err.to_string()))?;
            let removed = guard.documents.remove(&id.0);
            if let Some(meta) = removed {
                guard.hash_to_doc.remove(&meta.content_hash);
                guard.chunks.retain(|_, item| item.chunk.document_id != *id);
                Ok(true)
            } else {
                Ok(false)
            }
        })
    }

    fn health_check(&self) -> BoxFuture<'_, Result<(), RagError>> {
        Box::pin(async move { Ok(()) })
    }
}

const STOPWORDS: &[&str] = &[
    "all", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for", "from", "how", "in",
    "into", "is", "it", "must", "of", "on", "or", "that", "the", "this", "to", "was", "were",
    "what", "when", "where", "who", "with", "within",
];

fn tokenize(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .map(str::to_ascii_lowercase)
        .filter(|tok| tok.len() >= 2 && !STOPWORDS.contains(&tok.as_str()))
        .collect()
}
