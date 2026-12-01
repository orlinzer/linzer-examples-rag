use std::convert::Infallible;
use std::sync::Arc;

use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use base64::Engine as _;
use futures_util::stream::{self, Stream};
use serde::{Deserialize, Serialize};
use tower_http::limit::RequestBodyLimitLayer;
use tower_http::trace::TraceLayer;

use crate::config::AppConfig;
use crate::domain::service::RagService;
use crate::domain::{DocumentId, QueryRequest, RagError};

const MAX_BODY_BYTES: usize = 20 * 1024 * 1024;

/// Shared application state injected into Axum handlers.
#[derive(Clone)]
pub struct AppState {
    pub config: AppConfig,
    pub rag: Arc<RagService>,
}

#[derive(Debug, Serialize)]
struct HealthResponse {
    status: &'static str,
    service: &'static str,
    version: &'static str,
}

#[derive(Debug, Serialize)]
struct ReadinessResponse {
    status: &'static str,
    vector_store: &'static str,
    embed_model: String,
    chat_model: String,
    embedding_dimension: usize,
}

#[derive(Debug, Deserialize)]
pub struct IngestPayload {
    pub filename: String,
    #[serde(default)]
    pub content: Option<String>,
    #[serde(default)]
    pub content_base64: Option<String>,
    #[serde(default = "default_namespace")]
    pub namespace: String,
    #[serde(default)]
    pub redact_pii: bool,
}

fn default_namespace() -> String {
    "default".to_string()
}

#[derive(Debug, Serialize)]
struct ErrorBody {
    error: String,
}

struct ApiError(RagError);

impl From<RagError> for ApiError {
    fn from(value: RagError) -> Self {
        Self(value)
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status = match &self.0 {
            RagError::InvalidRequest(_) | RagError::ParseError(_) => StatusCode::BAD_REQUEST,
            RagError::UnsupportedDocument(_) => StatusCode::UNSUPPORTED_MEDIA_TYPE,
            RagError::InvalidConfig(_)
            | RagError::EmbeddingError(_)
            | RagError::VectorStoreError(_)
            | RagError::RerankerError(_)
            | RagError::LlmError(_) => StatusCode::BAD_GATEWAY,
        };
        (
            status,
            Json(ErrorBody {
                error: self.0.to_string(),
            }),
        )
            .into_response()
    }
}

const DEMO_HTML: &str = r#"<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>linzer-examples-rag</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 780px; margin: 2.5rem auto; padding: 0 1rem; color: #111827; }
    code { background: #f3f4f6; padding: 0.15rem 0.35rem; border-radius: 4px; }
  </style>
</head>
<body>
  <h1>linzer-examples-rag</h1>
  <p>Privacy-first local RAG microservice (zero external cloud LLM calls).</p>
  <ul>
    <li>OpenAPI Spec: <a href="/openapi.json"><code>GET /openapi.json</code></a> &middot; Explorer: <a href="/docs"><code>GET /docs</code></a></li>
    <li>Ingest document: <code>POST /api/v1/documents</code></li>
    <li>Delete document (GDPR cascade): <code>DELETE /api/v1/documents/{id}</code></li>
    <li>Grounded Q&amp;A: <code>POST /api/v1/query</code> &middot; Streaming SSE: <code>POST /api/v1/query/stream</code></li>
    <li>Probes: <code>GET /healthz</code>, <code>GET /readyz</code></li>
  </ul>
</body>
</html>
"#;

const DOCS_HTML: &str = r#"<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>linzer-examples-rag — API Docs</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 820px; margin: 2rem auto; padding: 0 1rem; color: #111827; }
    pre { background: #111827; color: #f9fafb; padding: 1rem; border-radius: 8px; overflow-x: auto; }
  </style>
</head>
<body>
  <h1>linzer-examples-rag OpenAPI 3.1</h1>
  <p>Machine-readable schema available at <a href="/openapi.json">/openapi.json</a>.</p>
  <pre id="spec">Loading OpenAPI spec...</pre>
  <script>
    fetch('/openapi.json').then(r => r.json()).then(d => {
      document.getElementById('spec').textContent = JSON.stringify(d, null, 2);
    });
  </script>
</body>
</html>
"#;

/// Constructs the Axum HTTP router with ingestion, hybrid grounded Q&A, SSE streaming,
/// `OpenAPI` metadata, and health/readiness probes.
pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/", get(index))
        .route("/docs", get(docs))
        .route("/openapi.json", get(openapi_spec))
        .route("/healthz", get(healthz))
        .route("/readyz", get(readyz))
        .route("/api/v1/documents", post(ingest_document))
        .route("/api/v1/documents/{id}", delete(delete_document))
        .route("/api/v1/query", post(query_rag))
        .route("/api/v1/query/stream", post(query_rag_stream))
        .layer(RequestBodyLimitLayer::new(MAX_BODY_BYTES))
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

async fn index() -> Html<&'static str> {
    Html(DEMO_HTML)
}

async fn docs() -> Html<&'static str> {
    Html(DOCS_HTML)
}

async fn openapi_spec() -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "openapi": "3.1.0",
        "info": {
            "title": "linzer-examples-rag",
            "version": env!("CARGO_PKG_VERSION"),
            "description": "Privacy-first local RAG microservice with hybrid pgvector + full-text RRF retrieval and inline citations."
        },
        "paths": {
            "/healthz": { "get": { "summary": "Liveness probe" } },
            "/readyz": { "get": { "summary": "Readiness probe" } },
            "/api/v1/documents": { "post": { "summary": "Ingest a PDF, Markdown, or TXT document (idempotent SHA-256 + optional PII redaction)" } },
            "/api/v1/documents/{id}": { "delete": { "summary": "Cascading GDPR deletion of a document and its chunks" } },
            "/api/v1/query": { "post": { "summary": "Grounded Q&A with inline citations and low-confidence refusal" } },
            "/api/v1/query/stream": { "post": { "summary": "Server-Sent Events (SSE) streaming grounded Q&A" } }
        }
    }))
}

async fn healthz() -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok",
        service: "linzer-rag",
        version: env!("CARGO_PKG_VERSION"),
    })
}

async fn readyz(State(state): State<AppState>) -> impl IntoResponse {
    match state.rag.health_check().await {
        Ok(()) => (
            StatusCode::OK,
            Json(ReadinessResponse {
                status: "ready",
                vector_store: "ok",
                embed_model: state.config.embed_model,
                chat_model: state.config.chat_model,
                embedding_dimension: state.rag.embedding_dimension(),
            }),
        ),
        Err(_) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(ReadinessResponse {
                status: "degraded",
                vector_store: "unavailable",
                embed_model: state.config.embed_model,
                chat_model: state.config.chat_model,
                embedding_dimension: state.rag.embedding_dimension(),
            }),
        ),
    }
}

async fn ingest_document(
    State(state): State<AppState>,
    Json(payload): Json<IngestPayload>,
) -> Result<impl IntoResponse, ApiError> {
    let bytes = match (payload.content, payload.content_base64) {
        (Some(text), None) => text.into_bytes(),
        (None, Some(encoded)) => base64::engine::general_purpose::STANDARD
            .decode(encoded.as_bytes())
            .map_err(|err| RagError::InvalidRequest(format!("invalid base64 payload: {err}")))?,
        _ => {
            return Err(ApiError(RagError::InvalidRequest(
                "provide exactly one of 'content' or 'content_base64'".to_string(),
            )));
        }
    };

    let result = state
        .rag
        .ingest(
            &payload.filename,
            &bytes,
            &payload.namespace,
            payload.redact_pii,
        )
        .await?;

    let status = if result.deduplicated {
        StatusCode::OK
    } else {
        StatusCode::CREATED
    };
    Ok((status, Json(result)))
}

async fn delete_document(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<StatusCode, ApiError> {
    let existed = state.rag.delete_document(&DocumentId(id)).await?;
    if existed {
        Ok(StatusCode::NO_CONTENT)
    } else {
        Ok(StatusCode::NOT_FOUND)
    }
}

async fn query_rag(
    State(state): State<AppState>,
    Json(request): Json<QueryRequest>,
) -> Result<Json<crate::domain::QueryResponse>, ApiError> {
    let answer = state.rag.query(&request).await?;
    Ok(Json(answer))
}

async fn query_rag_stream(
    State(state): State<AppState>,
    Json(request): Json<QueryRequest>,
) -> Result<Sse<impl Stream<Item = Result<Event, Infallible>>>, ApiError> {
    let response = state.rag.query(&request).await?;

    let mut events: Vec<Result<Event, Infallible>> = Vec::new();
    for token in response.answer.split_whitespace() {
        events.push(Ok(Event::default()
            .event("token")
            .data(format!("{token} "))));
    }

    let citations_json =
        serde_json::to_string(&response.citations).unwrap_or_else(|_| "[]".to_string());
    events.push(Ok(Event::default().event("citations").data(citations_json)));
    events.push(Ok(Event::default()
        .event("done")
        .data(if response.refused { "refused" } else { "ok" })));

    Ok(Sse::new(stream::iter(events)).keep_alive(KeepAlive::default()))
}

#[cfg(test)]
mod tests {
    use std::net::{IpAddr, Ipv4Addr, SocketAddr};

    use axum::body::Body;
    use axum::http::Request;
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    use super::*;
    use crate::adapters::{
        CompositeDocumentParser, DeterministicMockEmbedder, InMemoryVectorStore, MockLlmProvider,
        NoOpReranker,
    };
    use crate::config::{LlmMode, StorageMode};
    use crate::domain::service::RagServiceOptions;

    fn test_state() -> AppState {
        let config = AppConfig {
            bind_addr: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8200),
            storage_mode: StorageMode::Memory,
            llm_mode: LlmMode::Mock,
            database_url: "postgres://rag:test@localhost:5433/linzer_rag".to_string(),
            ollama_base_url: "http://localhost:11434/v1".to_string(),
            embed_model: "nomic-embed-text".to_string(),
            chat_model: "qwen2.5:1.5b".to_string(),
            embedding_dimension: 768,
            chunk_size: 200,
            chunk_overlap: 40,
            embed_concurrency: 2,
            min_retrieval_score: 0.01,
        };
        let rag = Arc::new(RagService::new(
            Arc::new(CompositeDocumentParser::new()),
            Arc::new(DeterministicMockEmbedder::new(config.embedding_dimension)),
            Arc::new(InMemoryVectorStore::new()),
            Arc::new(NoOpReranker),
            Arc::new(MockLlmProvider),
            RagServiceOptions {
                chunk_size: config.chunk_size,
                chunk_overlap: config.chunk_overlap,
                embed_concurrency: config.embed_concurrency,
                min_retrieval_score: config.min_retrieval_score,
            },
        ));
        AppState { config, rag }
    }

    async fn post_json(
        app: &Router,
        uri: &str,
        payload: &serde_json::Value,
    ) -> (StatusCode, Vec<u8>) {
        let res = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(uri)
                    .header("content-type", "application/json")
                    .body(Body::from(payload.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = res.status();
        let bytes = res.into_body().collect().await.unwrap().to_bytes().to_vec();
        (status, bytes)
    }

    #[tokio::test]
    async fn healthz_readyz_and_openapi_return_ok() {
        let app = build_router(test_state());

        for path in ["/healthz", "/readyz", "/openapi.json", "/docs"] {
            let res = app
                .clone()
                .oneshot(Request::builder().uri(path).body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(res.status(), StatusCode::OK, "failed on {path}");
        }
    }

    #[tokio::test]
    async fn ingest_deduplicate_and_gdpr_delete() {
        let app = build_router(test_state());
        let payload = serde_json::json!({
            "filename": "gdpr-policy.md",
            "namespace": "legal",
            "redact_pii": true,
            "content": "All customer records stay on premises. Contact dpo@example.com for GDPR deletion."
        });

        let (s1, b1) = post_json(&app, "/api/v1/documents", &payload).await;
        assert_eq!(s1, StatusCode::CREATED);
        let j1: serde_json::Value = serde_json::from_slice(&b1).unwrap();
        assert_eq!(j1["deduplicated"], false);
        assert_eq!(j1["pii_redactions"], 1);
        let doc_id = j1["document_id"].as_str().unwrap().to_string();

        let (s2, b2) = post_json(&app, "/api/v1/documents", &payload).await;
        assert_eq!(s2, StatusCode::OK);
        let j2: serde_json::Value = serde_json::from_slice(&b2).unwrap();
        assert_eq!(j2["deduplicated"], true);
        assert_eq!(j2["document_id"], doc_id);

        let del = app
            .oneshot(
                Request::builder()
                    .method("DELETE")
                    .uri(format!("/api/v1/documents/{doc_id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(del.status(), StatusCode::NO_CONTENT);
    }

    #[tokio::test]
    async fn query_returns_citations_streams_sse_and_refuses_empty_namespace() {
        let app = build_router(test_state());
        let ingest = serde_json::json!({
            "filename": "gdpr-policy.md",
            "namespace": "legal",
            "redact_pii": true,
            "content": "All customer records stay on premises. Contact dpo@example.com for GDPR deletion."
        });
        let (st, _) = post_json(&app, "/api/v1/documents", &ingest).await;
        assert_eq!(st, StatusCode::CREATED);

        let query = serde_json::json!({
            "question": "Where do customer records stay for GDPR?",
            "namespace": "legal",
            "top_k": 3
        });
        let (qs, qb) = post_json(&app, "/api/v1/query", &query).await;
        assert_eq!(qs, StatusCode::OK);
        let qj: serde_json::Value = serde_json::from_slice(&qb).unwrap();
        assert_eq!(qj["refused"], false);
        assert!(!qj["answer"].as_str().unwrap().contains("dpo@example.com"));
        assert_eq!(qj["citations"].as_array().unwrap().len(), 1);

        let (ss, sb) = post_json(&app, "/api/v1/query/stream", &query).await;
        assert_eq!(ss, StatusCode::OK);
        let stext = String::from_utf8(sb).unwrap();
        assert!(stext.contains("event: token"));
        assert!(stext.contains("event: citations"));
        assert!(stext.contains("event: done"));

        let empty_ns = serde_json::json!({
            "question": "Where do customer records stay?",
            "namespace": "finance",
            "top_k": 3
        });
        let (rs, rb) = post_json(&app, "/api/v1/query", &empty_ns).await;
        assert_eq!(rs, StatusCode::OK);
        let rj: serde_json::Value = serde_json::from_slice(&rb).unwrap();
        assert_eq!(rj["refused"], true);
    }
}
