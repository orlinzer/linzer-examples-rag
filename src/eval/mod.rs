use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::adapters::{
    CompositeDocumentParser, DeterministicMockEmbedder, InMemoryVectorStore, MockLlmProvider,
    NoOpReranker,
};
use crate::domain::service::{RagService, RagServiceOptions};
use crate::domain::{DocumentId, QueryRequest, RagError};
use crate::ports::{EmbeddingProvider, VectorStore};

/// Fixture document included in the CI-safe golden evaluation corpus.
#[derive(Debug, Clone)]
pub struct GoldenDocument {
    pub slug: &'static str,
    pub filename: &'static str,
    pub namespace: &'static str,
    pub content: &'static str,
}

/// Single golden-set case used by the CI-safe retrieval evaluation harness.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalCase {
    pub query: String,
    pub namespace: Option<String>,
    pub expected_slugs: Vec<String>,
    pub expect_refusal: bool,
}

/// Per-case evaluation detail for debugging retrieval regressions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalCaseResult {
    pub query: String,
    pub first_match_rank: Option<usize>,
    pub reciprocal_rank: f32,
    pub refused: bool,
    pub refusal_correct: bool,
}

/// Summary retrieval quality metrics (`Recall@1`, `Recall@k`, Mean Reciprocal Rank, refusal accuracy).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalReport {
    pub cases_evaluated: usize,
    pub answerable_cases: usize,
    pub unanswerable_cases: usize,
    pub k: usize,
    pub recall_at_1: f32,
    pub recall_at_k: f32,
    pub mrr: f32,
    pub refusal_accuracy: f32,
    pub results: Vec<EvalCaseResult>,
}

/// Returns the deterministic on-premises enterprise golden corpus.
#[must_use]
pub fn default_golden_corpus() -> Vec<GoldenDocument> {
    vec![
        GoldenDocument {
            slug: "gdpr-residency",
            filename: "gdpr-data-residency.md",
            namespace: "compliance",
            content: "# GDPR Data Residency Policy\n\nAll European customer documents must remain strictly on-premises inside air-gapped networks with zero outbound cloud LLM egress. Deletion requests cascade across both metadata and vector chunk tables immediately.",
        },
        GoldenDocument {
            slug: "key-rotation",
            filename: "encryption-key-rotation.md",
            namespace: "security",
            content: "# Encryption & Key Rotation Standard\n\nAES-256-GCM data encryption keys rotate automatically every 90 days using the internal Hardware Security Module (HSM). TLS 1.3 is mandatory for all internal service-to-service traffic.",
        },
        GoldenDocument {
            slug: "incident-response",
            filename: "incident-response-playbook.md",
            namespace: "security",
            content: "# Security Incident Response Playbook\n\nSeverity-1 data breach incidents require notifying the Data Protection Officer within 4 hours and filing supervisory GDPR notification within 72 hours. Preserve immutable audit logs during containment.",
        },
        GoldenDocument {
            slug: "payroll-iban",
            filename: "payroll-processing.md",
            namespace: "finance",
            content: "# Payroll & IBAN Verification Guide\n\nMonthly European payroll disbursements run on the 25th business day via SEPA XML transfers. Employee IBAN numbers and email addresses must be PII-redacted prior to indexing in internal knowledge search.",
        },
        GoldenDocument {
            slug: "sla-tiers",
            filename: "enterprise-sla-tiers.md",
            namespace: "operations",
            content: "# Enterprise Support SLA Tiers\n\nPlatinum tier guarantees 99.95% monthly uptime and a 15-minute response time for critical outages. Standard tier provides business-hours support with a 4-hour response SLA.",
        },
        GoldenDocument {
            slug: "airgap-bootstrap",
            filename: "airgapped-deployment.md",
            namespace: "operations",
            content: "# Air-Gapped Model Bootstrap Procedure\n\nBefore starting the air-gapped rag_internal Docker network, operators execute docker compose --profile init run --rm ollama-init to pre-pull nomic-embed-text and qwen2.5:1.5b weights into the persistent volume.",
        },
    ]
}

/// Returns the golden evaluation cases covering both answerable and unanswerable (refusal) queries.
#[must_use]
pub fn default_eval_cases() -> Vec<EvalCase> {
    vec![
        EvalCase {
            query: "Where must European customer documents remain under GDPR data residency?"
                .to_string(),
            namespace: None,
            expected_slugs: vec!["gdpr-residency".to_string()],
            expect_refusal: false,
        },
        EvalCase {
            query: "How often do AES-256-GCM encryption keys rotate in the HSM?".to_string(),
            namespace: Some("security".to_string()),
            expected_slugs: vec!["key-rotation".to_string()],
            expect_refusal: false,
        },
        EvalCase {
            query: "Within how many hours must supervisory GDPR notification be filed for a Severity-1 breach?".to_string(),
            namespace: Some("security".to_string()),
            expected_slugs: vec!["incident-response".to_string()],
            expect_refusal: false,
        },
        EvalCase {
            query: "When do monthly SEPA XML payroll disbursements run?".to_string(),
            namespace: Some("finance".to_string()),
            expected_slugs: vec!["payroll-iban".to_string()],
            expect_refusal: false,
        },
        EvalCase {
            query: "What uptime and response time does the Platinum SLA tier guarantee?"
                .to_string(),
            namespace: Some("operations".to_string()),
            expected_slugs: vec!["sla-tiers".to_string()],
            expect_refusal: false,
        },
        EvalCase {
            query: "How do operators pre-pull Ollama nomic-embed-text weights before air-gapped startup?".to_string(),
            namespace: Some("operations".to_string()),
            expected_slugs: vec!["airgap-bootstrap".to_string()],
            expect_refusal: false,
        },
        EvalCase {
            query: "What is the recipe for chocolate lava cake?".to_string(),
            namespace: Some("finance".to_string()),
            expected_slugs: Vec::new(),
            expect_refusal: true,
        },
        EvalCase {
            query: "Who won the 1998 FIFA World Cup?".to_string(),
            namespace: Some("security".to_string()),
            expected_slugs: Vec::new(),
            expect_refusal: true,
        },
    ]
}

#[allow(clippy::cast_precision_loss)]
async fn evaluate_case(
    case: EvalCase,
    top_k: usize,
    embedder: &dyn EmbeddingProvider,
    store: &dyn VectorStore,
    rag: &RagService,
    slug_by_doc_id: &HashMap<DocumentId, String>,
) -> Result<EvalCaseResult, RagError> {
    let query_vec = embedder
        .embed_batch(std::slice::from_ref(&case.query))
        .await?
        .into_iter()
        .next()
        .ok_or_else(|| RagError::EmbeddingError("empty query vector".to_string()))?;

    let retrieved = store
        .hybrid_search(&case.query, &query_vec, case.namespace.as_deref(), top_k)
        .await?;

    let qa_response = rag
        .query(&QueryRequest {
            question: case.query.clone(),
            namespace: case.namespace.clone(),
            top_k,
        })
        .await?;

    let refusal_correct = qa_response.refused == case.expect_refusal;
    if case.expect_refusal {
        return Ok(EvalCaseResult {
            query: case.query,
            first_match_rank: None,
            reciprocal_rank: 0.0,
            refused: qa_response.refused,
            refusal_correct,
        });
    }

    let expected: HashSet<&str> = case.expected_slugs.iter().map(String::as_str).collect();
    let first_match_rank = retrieved.iter().enumerate().find_map(|(idx, item)| {
        slug_by_doc_id
            .get(&item.chunk.document_id)
            .filter(|slug| expected.contains(slug.as_str()))
            .map(|_| idx + 1)
    });
    let reciprocal_rank = first_match_rank.map_or(0.0, |rank| 1.0 / rank as f32);

    Ok(EvalCaseResult {
        query: case.query,
        first_match_rank,
        reciprocal_rank,
        refused: qa_response.refused,
        refusal_correct,
    })
}

/// Runs the deterministic CI-safe retrieval evaluation suite and computes `Recall@1`, `Recall@k`,
/// Mean Reciprocal Rank (MRR), and refusal accuracy.
#[allow(clippy::cast_precision_loss)]
pub async fn run_golden_evaluation(k: usize) -> Result<EvalReport, RagError> {
    let top_k = k.max(1);
    let embedder = Arc::new(DeterministicMockEmbedder::new(768));
    let store = Arc::new(InMemoryVectorStore::new());
    let rag = RagService::new(
        Arc::new(CompositeDocumentParser::new()),
        Arc::clone(&embedder) as Arc<dyn EmbeddingProvider>,
        Arc::clone(&store) as Arc<dyn VectorStore>,
        Arc::new(NoOpReranker),
        Arc::new(MockLlmProvider),
        RagServiceOptions {
            chunk_size: 400,
            chunk_overlap: 60,
            embed_concurrency: 4,
            min_retrieval_score: 0.01,
        },
    );

    let mut slug_by_doc_id = HashMap::<DocumentId, String>::new();
    for doc in default_golden_corpus() {
        let res = rag
            .ingest(doc.filename, doc.content.as_bytes(), doc.namespace, true)
            .await?;
        slug_by_doc_id.insert(res.document_id, doc.slug.to_string());
    }

    let cases = default_eval_cases();
    let mut results = Vec::with_capacity(cases.len());
    let mut answerable_cases = 0usize;
    let mut unanswerable_cases = 0usize;
    let mut first_rank_hits = 0usize;
    let mut within_k_hits = 0usize;
    let mut rr_sum = 0.0_f32;
    let mut refusal_passes = 0usize;

    for case in cases {
        let expect_refusal = case.expect_refusal;
        let outcome = evaluate_case(
            case,
            top_k,
            embedder.as_ref(),
            store.as_ref(),
            &rag,
            &slug_by_doc_id,
        )
        .await?;

        if expect_refusal {
            unanswerable_cases += 1;
            if outcome.refusal_correct {
                refusal_passes += 1;
            }
        } else {
            answerable_cases += 1;
            if outcome.first_match_rank == Some(1) {
                first_rank_hits += 1;
            }
            if outcome.first_match_rank.is_some() {
                within_k_hits += 1;
            }
            rr_sum += outcome.reciprocal_rank;
        }
        results.push(outcome);
    }

    let denom_ans = answerable_cases.max(1) as f32;
    let denom_unans = unanswerable_cases.max(1) as f32;

    Ok(EvalReport {
        cases_evaluated: results.len(),
        answerable_cases,
        unanswerable_cases,
        k: top_k,
        recall_at_1: first_rank_hits as f32 / denom_ans,
        recall_at_k: within_k_hits as f32 / denom_ans,
        mrr: rr_sum / denom_ans,
        refusal_accuracy: refusal_passes as f32 / denom_unans,
        results,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn golden_retrieval_evaluation_meets_quality_gates() {
        let report = run_golden_evaluation(3).await.expect("eval runs cleanly");
        assert_eq!(report.answerable_cases, 6);
        assert_eq!(report.unanswerable_cases, 2);
        assert!(
            report.recall_at_k >= 0.85,
            "Recall@3 below threshold: {}",
            report.recall_at_k
        );
        assert!(report.mrr >= 0.80, "MRR below threshold: {}", report.mrr);
        assert!(
            (report.refusal_accuracy - 1.0).abs() < f32::EPSILON,
            "Refusal accuracy below 1.0: {}",
            report.refusal_accuracy
        );
    }
}
