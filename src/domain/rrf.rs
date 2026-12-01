use std::collections::HashMap;

use crate::domain::{DocumentChunk, RetrievedChunk};

/// Default Reciprocal Rank Fusion smoothing constant (`k = 60`).
pub const DEFAULT_RRF_K: f32 = 60.0;

/// Fuses dense vector rankings and full-text lexical rankings using Reciprocal Rank Fusion:
/// `score(d) = sum_r 1 / (k + rank_r(d))`.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn fuse_rrf(
    vector_ranked: &[DocumentChunk],
    lexical_ranked: &[DocumentChunk],
    k: f32,
    top_k: usize,
) -> Vec<RetrievedChunk> {
    let mut scores: HashMap<String, (DocumentChunk, f32)> = HashMap::new();

    for (idx, chunk) in vector_ranked.iter().enumerate() {
        let rank = (idx + 1) as f32;
        let entry = scores
            .entry(chunk.id.0.clone())
            .or_insert_with(|| (chunk.clone(), 0.0));
        entry.1 += 1.0 / (k + rank);
    }

    for (idx, chunk) in lexical_ranked.iter().enumerate() {
        let rank = (idx + 1) as f32;
        let entry = scores
            .entry(chunk.id.0.clone())
            .or_insert_with(|| (chunk.clone(), 0.0));
        entry.1 += 1.0 / (k + rank);
    }

    let mut fused: Vec<RetrievedChunk> = scores
        .into_values()
        .map(|(chunk, score)| RetrievedChunk { chunk, score })
        .collect();
    fused.sort_by(|a, b| b.score.total_cmp(&a.score));
    fused.truncate(top_k);
    fused
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::{ChunkId, DocumentId};

    fn chunk(id: &str) -> DocumentChunk {
        DocumentChunk {
            id: ChunkId(id.to_string()),
            document_id: DocumentId("doc-1".to_string()),
            chunk_index: 0,
            page_number: Some(1),
            namespace: "default".to_string(),
            content: id.to_string(),
        }
    }

    #[test]
    fn boosts_chunks_present_in_both_vector_and_lexical_rankings() {
        let vec_rank = vec![chunk("c1"), chunk("c2"), chunk("c3")];
        let fts_rank = vec![chunk("c2"), chunk("c4")];

        let fused = fuse_rrf(&vec_rank, &fts_rank, DEFAULT_RRF_K, 3);
        assert_eq!(fused[0].chunk.id, ChunkId("c2".to_string()));
        assert_eq!(fused.len(), 3);
    }
}
