use std::error::Error;
use std::sync::Arc;

use linzer_rag::adapters::{
    DeterministicMockEmbedder, InMemoryVectorStore, MockLlmProvider, NoOpReranker,
    PlainTextDocumentParser,
};
use linzer_rag::api::{AppState, build_router};
use linzer_rag::config::AppConfig;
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
    let dim = config.embedding_dimension;

    let state = AppState {
        config,
        parser: Arc::new(PlainTextDocumentParser),
        embedder: Arc::new(DeterministicMockEmbedder::new(dim)),
        vector_store: Arc::new(InMemoryVectorStore::new()),
        reranker: Arc::new(NoOpReranker),
        llm: Arc::new(MockLlmProvider),
    };

    let app = build_router(state);
    let listener = TcpListener::bind(bind_addr).await?;
    info!(%bind_addr, "linzer-rag walking skeleton listening");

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
