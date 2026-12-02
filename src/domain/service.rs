use std::sync::Arc;

use sha2::{Digest, Sha256};
use tokio::sync::Semaphore;
use uuid::Uuid;

use crate::domain::chunker::TextChunker;
use crate::domain::pii::redact_pii;
use crate::domain::{
    DocumentId, DocumentMetadata, EmbeddedChunk, IngestResponse, QueryRequest, QueryResponse,
    RagError,
};
use crate::ports::{DocumentParser, EmbeddingProvider, LlmProvider, Reranker, VectorStore};

const EMBED_BATCH_SIZE: usize = 16;

/// Pure hexagonal RAG orchestrator depending exclusively on port traits.
#[derive(Clone)]
pub struct RagService {
    parser: Arc<dyn DocumentParser>,
    embedder: Arc<dyn EmbeddingProvider>,
    vector_store: Arc<dyn VectorStore>,
    reranker: Arc<dyn Reranker>,
    llm: Arc<dyn LlmProvider>,
    chunker: TextChunker,
    embed_concurrency: usize,
    min_retrieval_score: f32,
}

/// Tuning options for [`RagService`].
#[derive(Debug, Clone, Copy)]
pub struct RagServiceOptions {
    pub chunk_size: usize,
    pub chunk_overlap: usize,
    pub embed_concurrency: usize,
    pub min_retrieval_score: f32,
}

impl RagService {
    #[must_use]
    pub fn new(
        parser: Arc<dyn DocumentParser>,
        embedder: Arc<dyn EmbeddingProvider>,
        vector_store: Arc<dyn VectorStore>,
        reranker: Arc<dyn Reranker>,
        llm: Arc<dyn LlmProvider>,
        options: RagServiceOptions,
    ) -> Self {
        Self {
            parser,
            embedder,
            vector_store,
            reranker,
            llm,
            chunker: TextChunker::new(options.chunk_size, options.chunk_overlap),
            embed_concurrency: options.embed_concurrency.max(1),
            min_retrieval_score: options.min_retrieval_score,
        }
    }

    /// Parses, optionally PII-redacts, deduplicates by SHA-256 content hash, chunks,
    /// embeds with bounded concurrency, and indexes a document into [`VectorStore`].
    pub async fn ingest(
        &self,
        filename: &str,
        bytes: &[u8],
        namespace: &str,
        enable_pii_redaction: bool,
    ) -> Result<IngestResponse, RagError> {
        if filename.trim().is_empty() {
            return Err(RagError::InvalidRequest(
                "filename must not be empty".to_string(),
            ));
        }
        if bytes.is_empty() {
            return Err(RagError::InvalidRequest(
                "document content must not be empty".to_string(),
            ));
        }

        let parsed = self.parser.parse(filename, bytes)?;
        let (clean_text, pii_redactions) = if enable_pii_redaction {
            let res = redact_pii(&parsed.content);
            (res.redacted_text, res.total_redactions)
        } else {
            (parsed.content, 0)
        };

        let content_hash = sha256_hex(clean_text.as_bytes());
        if let Some(existing_id) = self
            .vector_store
            .find_by_content_hash(&content_hash)
            .await?
        {
            return Ok(IngestResponse {
                document_id: existing_id,
                filename: filename.to_string(),
                namespace: namespace.to_string(),
                content_hash,
                deduplicated: true,
                chunks_indexed: 0,
                pii_redactions,
            });
        }

        let document_id = DocumentId(Uuid::new_v4().to_string());
        let chunks =
            self.chunker
                .chunk_document(&document_id, namespace, &clean_text, parsed.page_count);
        if chunks.is_empty() {
            return Err(RagError::ParseError(
                "document contained no indexable text".to_string(),
            ));
        }

        let semaphore = Arc::new(Semaphore::new(self.embed_concurrency));
        let mut embedded_chunks = Vec::with_capacity(chunks.len());

        for batch in chunks.chunks(EMBED_BATCH_SIZE) {
            let _permit = semaphore
                .acquire()
                .await
                .map_err(|err| RagError::EmbeddingError(err.to_string()))?;
            let texts: Vec<String> = batch.iter().map(|c| c.content.clone()).collect();
            let vectors = self.embedder.embed_batch(&texts).await?;
            if vectors.len() != batch.len() {
                return Err(RagError::EmbeddingError(format!(
                    "embedder returned {} vectors for {} chunks",
                    vectors.len(),
                    batch.len()
                )));
            }

            for (chunk, embedding) in batch.iter().cloned().zip(vectors) {
                embedded_chunks.push(EmbeddedChunk { chunk, embedding });
            }
        }

        let metadata = DocumentMetadata {
            filename: filename.to_string(),
            namespace: namespace.to_string(),
            content_hash: content_hash.clone(),
        };
        let chunks_indexed = embedded_chunks.len();
        self.vector_store
            .upsert_document(&document_id, &metadata, &embedded_chunks)
            .await?;

        Ok(IngestResponse {
            document_id,
            filename: filename.to_string(),
            namespace: namespace.to_string(),
            content_hash,
            deduplicated: false,
            chunks_indexed,
            pii_redactions,
        })
    }

    /// Cascading GDPR deletion of a document and all of its chunks.
    pub async fn delete_document(&self, id: &DocumentId) -> Result<bool, RagError> {
        self.vector_store.delete_document(id).await
    }

    /// Runs hybrid retrieval, optional reranking, low-confidence refusal guard, and grounded generation.
    pub async fn query(&self, request: &QueryRequest) -> Result<QueryResponse, RagError> {
        if request.question.trim().is_empty() {
            return Err(RagError::InvalidRequest(
                "question must not be empty".to_string(),
            ));
        }
        let top_k = request.top_k.clamp(1, 20);

        let query_vec = self
            .embedder
            .embed_batch(std::slice::from_ref(&request.question))
            .await?
            .into_iter()
            .next()
            .ok_or_else(|| RagError::EmbeddingError("empty embedding response".to_string()))?;

        let candidates = self
            .vector_store
            .hybrid_search(
                &request.question,
                &query_vec,
                request.namespace.as_deref(),
                top_k.saturating_mul(2),
            )
            .await?;

        let reranked = self
            .reranker
            .rerank(&request.question, candidates, top_k)
            .await?;

        let top_score = reranked.first().map_or(0.0, |c| c.score);
        if reranked.is_empty() || top_score < self.min_retrieval_score {
            return Ok(QueryResponse {
                answer: "I cannot answer this question because no sufficiently relevant local documents were found.".to_string(),
                citations: Vec::new(),
                refused: true,
            });
        }

        self.llm.generate(&request.question, &reranked).await
    }

    pub async fn health_check(&self) -> Result<(), RagError> {
        self.vector_store.health_check().await
    }

    #[must_use]
    pub fn embedding_dimension(&self) -> usize {
        self.embedder.dimension()
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}
