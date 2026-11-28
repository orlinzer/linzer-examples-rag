use std::env;
use std::net::SocketAddr;

use crate::domain::RagError;

/// Validated runtime configuration loaded fail-fast from environment variables.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppConfig {
    pub bind_addr: SocketAddr,
    pub database_url: String,
    pub ollama_base_url: String,
    pub embed_model: String,
    pub chat_model: String,
    pub embedding_dimension: usize,
}

impl AppConfig {
    pub fn from_env() -> Result<Self, RagError> {
        let bind_raw = env::var("RAG_BIND_ADDR").unwrap_or_else(|_| "0.0.0.0:8200".to_string());
        let bind_addr = bind_raw.parse::<SocketAddr>().map_err(|err| {
            RagError::InvalidConfig(format!("RAG_BIND_ADDR '{bind_raw}' is invalid: {err}"))
        })?;

        let database_url = env::var("DATABASE_URL").unwrap_or_else(|_| {
            "postgres://rag:rag_local_dev_only@postgres:5432/linzer_rag".to_string()
        });
        if database_url.trim().is_empty() {
            return Err(RagError::InvalidConfig(
                "DATABASE_URL must not be empty".to_string(),
            ));
        }

        let ollama_base_url =
            env::var("OLLAMA_BASE_URL").unwrap_or_else(|_| "http://ollama:11434/v1".to_string());
        if !ollama_base_url.starts_with("http://") && !ollama_base_url.starts_with("https://") {
            return Err(RagError::InvalidConfig(format!(
                "OLLAMA_BASE_URL must start with http:// or https://, got '{ollama_base_url}'"
            )));
        }

        let embed_model =
            env::var("OLLAMA_EMBED_MODEL").unwrap_or_else(|_| "nomic-embed-text".to_string());
        let chat_model =
            env::var("OLLAMA_CHAT_MODEL").unwrap_or_else(|_| "qwen2.5:1.5b".to_string());

        let dim_raw = env::var("EMBEDDING_DIMENSION").unwrap_or_else(|_| "768".to_string());
        let embedding_dimension = dim_raw.parse::<usize>().map_err(|_| {
            RagError::InvalidConfig(format!(
                "EMBEDDING_DIMENSION must be a positive integer, got '{dim_raw}'"
            ))
        })?;
        if embedding_dimension == 0 {
            return Err(RagError::InvalidConfig(
                "EMBEDDING_DIMENSION must be > 0".to_string(),
            ));
        }

        Ok(Self {
            bind_addr,
            database_url,
            ollama_base_url,
            embed_model,
            chat_model,
            embedding_dimension,
        })
    }
}
