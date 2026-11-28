use std::sync::Arc;

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{Html, IntoResponse};
use axum::routing::get;
use axum::{Json, Router};
use serde::Serialize;
use tower_http::trace::TraceLayer;

use crate::config::AppConfig;
use crate::ports::{DocumentParser, EmbeddingProvider, LlmProvider, Reranker, VectorStore};

/// Shared application state injected into Axum handlers via hexagonal port traits.
#[derive(Clone)]
pub struct AppState {
    pub config: AppConfig,
    pub parser: Arc<dyn DocumentParser>,
    pub embedder: Arc<dyn EmbeddingProvider>,
    pub vector_store: Arc<dyn VectorStore>,
    pub reranker: Arc<dyn Reranker>,
    pub llm: Arc<dyn LlmProvider>,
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

const DEMO_HTML: &str = r#"<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>linzer-examples-rag</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 720px; margin: 3rem auto; padding: 0 1rem; color: #111827; }
    code { background: #f3f4f6; padding: 0.15rem 0.35rem; border-radius: 4px; }
  </style>
</head>
<body>
  <h1>linzer-examples-rag</h1>
  <p>Privacy-first local RAG microservice (M1 walking skeleton).</p>
  <ul>
    <li>Liveness: <code>GET /healthz</code></li>
    <li>Readiness: <code>GET /readyz</code></li>
  </ul>
</body>
</html>
"#;

/// Constructs the Axum HTTP router with health/readiness probes and the embedded demo shell.
pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/", get(index))
        .route("/healthz", get(healthz))
        .route("/readyz", get(readyz))
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

async fn index() -> Html<&'static str> {
    Html(DEMO_HTML)
}

async fn healthz() -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok",
        service: "linzer-rag",
        version: env!("CARGO_PKG_VERSION"),
    })
}

async fn readyz(State(state): State<AppState>) -> impl IntoResponse {
    match state.vector_store.health_check().await {
        Ok(()) => (
            StatusCode::OK,
            Json(ReadinessResponse {
                status: "ready",
                vector_store: "ok",
                embed_model: state.config.embed_model,
                chat_model: state.config.chat_model,
                embedding_dimension: state.embedder.dimension(),
            }),
        ),
        Err(_) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(ReadinessResponse {
                status: "degraded",
                vector_store: "unavailable",
                embed_model: state.config.embed_model,
                chat_model: state.config.chat_model,
                embedding_dimension: state.embedder.dimension(),
            }),
        ),
    }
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
        DeterministicMockEmbedder, InMemoryVectorStore, MockLlmProvider, NoOpReranker,
        PlainTextDocumentParser,
    };
    use crate::domain::{ChunkId, DocumentChunk, DocumentId, EmbeddedChunk};

    fn test_state() -> AppState {
        AppState {
            config: AppConfig {
                bind_addr: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8200),
                database_url: "postgres://rag:test@localhost:5433/linzer_rag".to_string(),
                ollama_base_url: "http://localhost:11434/v1".to_string(),
                embed_model: "nomic-embed-text".to_string(),
                chat_model: "qwen2.5:1.5b".to_string(),
                embedding_dimension: 768,
            },
            parser: Arc::new(PlainTextDocumentParser),
            embedder: Arc::new(DeterministicMockEmbedder::new(768)),
            vector_store: Arc::new(InMemoryVectorStore::new()),
            reranker: Arc::new(NoOpReranker),
            llm: Arc::new(MockLlmProvider),
        }
    }

    #[tokio::test]
    async fn healthz_and_readyz_return_ok() {
        let app = build_router(test_state());

        let health = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/healthz")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(health.status(), StatusCode::OK);

        let ready = app
            .oneshot(
                Request::builder()
                    .uri("/readyz")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ready.status(), StatusCode::OK);

        let body = ready.into_body().collect().await.unwrap().to_bytes();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["status"], "ready");
        assert_eq!(json["embedding_dimension"], 768);
    }

    #[tokio::test]
    async fn hexagonal_mock_pipeline_end_to_end() {
        let state = test_state();
        let parsed = state
            .parser
            .parse("policy.md", b"All customer data stays on premises.")
            .expect("parse succeeds");

        let vectors = state
            .embedder
            .embed_batch(std::slice::from_ref(&parsed.content))
            .await
            .expect("embed succeeds");
        assert_eq!(vectors[0].len(), 768);

        let chunk = EmbeddedChunk {
            chunk: DocumentChunk {
                id: ChunkId("chunk-1".to_string()),
                document_id: DocumentId("doc-1".to_string()),
                chunk_index: 0,
                page_number: parsed.page_count,
                namespace: "legal".to_string(),
                content: parsed.content,
            },
            embedding: vectors[0].clone(),
        };

        state
            .vector_store
            .upsert_chunks(&[chunk])
            .await
            .expect("upsert succeeds");

        let hits = state
            .vector_store
            .hybrid_search("on premises", &vectors[0], Some("legal"), 3)
            .await
            .expect("search succeeds");
        assert_eq!(hits.len(), 1);

        let reranked = state
            .reranker
            .rerank("on premises", hits, 1)
            .await
            .expect("rerank succeeds");
        let answer = state
            .llm
            .generate("Where does customer data stay?", &reranked)
            .await
            .expect("llm succeeds");
        assert!(!answer.refused);
        assert_eq!(answer.citations.len(), 1);
    }
}
