use serde::{Deserialize, Serialize};

use crate::domain::DocumentId;

/// Single golden-set case used by the CI-safe retrieval evaluation harness (Milestone M3).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalCase {
    pub query: String,
    pub expected_document_ids: Vec<DocumentId>,
}

/// Summary retrieval quality metrics (`Recall@k` and Mean Reciprocal Rank).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalReport {
    pub cases_evaluated: usize,
    pub k: usize,
    pub recall_at_k: f32,
    pub mrr: f32,
}
