use std::fmt::Write;

use sqlx::{PgPool, Row};

use crate::domain::{
    ChunkId, DocumentChunk, DocumentId, DocumentMetadata, EmbeddedChunk, RagError, RetrievedChunk,
};
use crate::ports::{BoxFuture, VectorStore};

/// `PostgreSQL` + `pgvector` (`VECTOR(768)`) hybrid vector + full-text RRF store.
#[derive(Debug, Clone)]
pub struct PgVectorHybridStore {
    pool: PgPool,
}

impl PgVectorHybridStore {
    #[must_use]
    pub const fn new(pool: PgPool) -> Self {
        Self { pool }
    }
}

fn format_pgvector(values: &[f32]) -> String {
    let mut out = String::with_capacity(values.len() * 8 + 2);
    out.push('[');
    for (idx, val) in values.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(out, "{val}");
    }
    out.push(']');
    out
}

impl VectorStore for PgVectorHybridStore {
    fn find_by_content_hash<'a>(
        &'a self,
        content_hash: &'a str,
    ) -> BoxFuture<'a, Result<Option<DocumentId>, RagError>> {
        Box::pin(async move {
            let row = sqlx::query("SELECT id FROM documents WHERE content_hash = $1")
                .bind(content_hash)
                .fetch_optional(&self.pool)
                .await
                .map_err(|err| RagError::VectorStoreError(err.to_string()))?;

            Ok(row.map(|r| DocumentId(r.get::<String, _>("id"))))
        })
    }

    fn upsert_document<'a>(
        &'a self,
        id: &'a DocumentId,
        metadata: &'a DocumentMetadata,
        chunks: &'a [EmbeddedChunk],
    ) -> BoxFuture<'a, Result<(), RagError>> {
        Box::pin(async move {
            let mut tx = self
                .pool
                .begin()
                .await
                .map_err(|err| RagError::VectorStoreError(err.to_string()))?;

            sqlx::query(
                "INSERT INTO documents (id, filename, namespace, content_hash) VALUES ($1, $2, $3, $4)",
            )
            .bind(&id.0)
            .bind(&metadata.filename)
            .bind(&metadata.namespace)
            .bind(&metadata.content_hash)
            .execute(&mut *tx)
            .await
            .map_err(|err| RagError::VectorStoreError(err.to_string()))?;

            for item in chunks {
                let chunk_index = i32::try_from(item.chunk.chunk_index)
                    .map_err(|_| RagError::VectorStoreError("chunk_index overflow".to_string()))?;
                let page_number = item
                    .chunk
                    .page_number
                    .map(i32::try_from)
                    .transpose()
                    .map_err(|_| RagError::VectorStoreError("page_number overflow".to_string()))?;
                let vec_literal = format_pgvector(&item.embedding);

                sqlx::query(
                    "INSERT INTO document_chunks (id, document_id, chunk_index, page_number, content, embedding) \
                     VALUES ($1, $2, $3, $4, $5, $6::vector)",
                )
                .bind(&item.chunk.id.0)
                .bind(&item.chunk.document_id.0)
                .bind(chunk_index)
                .bind(page_number)
                .bind(&item.chunk.content)
                .bind(vec_literal)
                .execute(&mut *tx)
                .await
                .map_err(|err| RagError::VectorStoreError(err.to_string()))?;
            }

            tx.commit()
                .await
                .map_err(|err| RagError::VectorStoreError(err.to_string()))?;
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
            let vec_literal = format_pgvector(query_embedding);
            let limit = i64::try_from(top_k).unwrap_or(10);
            let candidate_limit = limit.saturating_mul(4).max(20);

            let rows = sqlx::query(
                "WITH vec_ranked AS ( \
                    SELECT c.id, ROW_NUMBER() OVER (ORDER BY c.embedding <=> $1::vector) AS rnk \
                    FROM document_chunks c \
                    JOIN documents d ON d.id = c.document_id \
                    WHERE ($3::text IS NULL OR d.namespace = $3) \
                    ORDER BY c.embedding <=> $1::vector \
                    LIMIT $4 \
                 ), \
                 fts_ranked AS ( \
                    SELECT c.id, ROW_NUMBER() OVER (ORDER BY ts_rank_cd(c.content_tsv, plainto_tsquery('english', $2)) DESC) AS rnk \
                    FROM document_chunks c \
                    JOIN documents d ON d.id = c.document_id \
                    WHERE ($3::text IS NULL OR d.namespace = $3) \
                      AND c.content_tsv @@ plainto_tsquery('english', $2) \
                    ORDER BY ts_rank_cd(c.content_tsv, plainto_tsquery('english', $2)) DESC \
                    LIMIT $4 \
                 ), \
                 rrf AS ( \
                    SELECT COALESCE(v.id, f.id) AS id, \
                           (COALESCE(1.0 / (60.0 + v.rnk), 0.0) + COALESCE(1.0 / (60.0 + f.rnk), 0.0))::real AS score \
                    FROM vec_ranked v \
                    FULL OUTER JOIN fts_ranked f ON v.id = f.id \
                 ) \
                 SELECT c.id, c.document_id, c.chunk_index, c.page_number, d.namespace, c.content, r.score \
                 FROM rrf r \
                 JOIN document_chunks c ON c.id = r.id \
                 JOIN documents d ON d.id = c.document_id \
                 ORDER BY r.score DESC \
                 LIMIT $5",
            )
            .bind(vec_literal)
            .bind(query_text)
            .bind(namespace)
            .bind(candidate_limit)
            .bind(limit)
            .fetch_all(&self.pool)
            .await
            .map_err(|err| RagError::VectorStoreError(err.to_string()))?;

            let mut results = Vec::with_capacity(rows.len());
            for row in rows {
                let chunk_index = usize::try_from(row.get::<i32, _>("chunk_index")).unwrap_or(0);
                let page_number = row
                    .get::<Option<i32>, _>("page_number")
                    .and_then(|p| u32::try_from(p).ok());
                results.push(RetrievedChunk {
                    chunk: DocumentChunk {
                        id: ChunkId(row.get::<String, _>("id")),
                        document_id: DocumentId(row.get::<String, _>("document_id")),
                        chunk_index,
                        page_number,
                        namespace: row.get::<String, _>("namespace"),
                        content: row.get::<String, _>("content"),
                    },
                    score: row.get::<f32, _>("score"),
                });
            }

            Ok(results)
        })
    }

    fn delete_document<'a>(&'a self, id: &'a DocumentId) -> BoxFuture<'a, Result<bool, RagError>> {
        Box::pin(async move {
            let result = sqlx::query("DELETE FROM documents WHERE id = $1")
                .bind(&id.0)
                .execute(&self.pool)
                .await
                .map_err(|err| RagError::VectorStoreError(err.to_string()))?;
            Ok(result.rows_affected() > 0)
        })
    }

    fn health_check(&self) -> BoxFuture<'_, Result<(), RagError>> {
        Box::pin(async move {
            sqlx::query("SELECT 1")
                .execute(&self.pool)
                .await
                .map(|_| ())
                .map_err(|err| RagError::VectorStoreError(err.to_string()))
        })
    }
}
