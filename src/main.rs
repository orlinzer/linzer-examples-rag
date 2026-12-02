use std::error::Error;
use std::sync::Arc;

use linzer_rag::adapters::{
    CompositeDocumentParser, DeterministicMockEmbedder, InMemoryVectorStore, MockLlmProvider,
    NoOpReranker, OpenAiCompatEmbeddingProvider, OpenAiCompatLlmProvider, PgVectorHybridStore,
};
use linzer_rag::api::{AppState, build_router};
use linzer_rag::config::{AppConfig, LlmMode, StorageMode};
use linzer_rag::domain::service::{RagService, RagServiceOptions};
use linzer_rag::ports::{EmbeddingProvider, LlmProvider, VectorStore};
use sqlx::postgres::PgPoolOptions;
use tokio::net::TcpListener;
use tracing::info;
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .json()
        .init();

    let config = AppConfig::from_env()?;
    let bind_addr = config.bind_addr;

    let vector_store: Arc<dyn VectorStore> = match config.storage_mode {
        StorageMode::Memory => Arc::new(InMemoryVectorStore::new()),
        StorageMode::Postgres => {
            let pool = PgPoolOptions::new()
                .max_connections(10)
                .connect(&config.database_url)
                .await?;
            Arc::new(PgVectorHybridStore::new(pool))
        }
    };

    let (embedder, llm): (Arc<dyn EmbeddingProvider>, Arc<dyn LlmProvider>) = match config.llm_mode
    {
        LlmMode::Mock => (
            Arc::new(DeterministicMockEmbedder::new(config.embedding_dimension)),
            Arc::new(MockLlmProvider),
        ),
        LlmMode::OpenAiCompat => (
            Arc::new(OpenAiCompatEmbeddingProvider::new(
                &config.ollama_base_url,
                config.embed_model.clone(),
                config.embedding_dimension,
            )?),
            Arc::new(OpenAiCompatLlmProvider::new(
                &config.ollama_base_url,
                config.chat_model.clone(),
            )?),
        ),
    };

    let rag = Arc::new(RagService::new(
        Arc::new(CompositeDocumentParser::new()),
        embedder,
        vector_store,
        Arc::new(NoOpReranker),
        llm,
        RagServiceOptions {
            chunk_size: config.chunk_size,
            chunk_overlap: config.chunk_overlap,
            embed_concurrency: config.embed_concurrency,
            min_retrieval_score: config.min_retrieval_score,
        },
    ));

    let state = AppState {
        config: config.clone(),
        rag,
    };

    let app = build_router(state);
    let listener = TcpListener::bind(bind_addr).await?;
    info!(
        %bind_addr,
        storage_mode = ?config.storage_mode,
        llm_mode = ?config.llm_mode,
        "linzer-rag listening"
    );

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;

    info!("linzer-rag shut down cleanly");
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut signal) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            signal.recv().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => {},
        () = terminate => {},
    }
}
