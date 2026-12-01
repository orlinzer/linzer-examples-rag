use std::env;
use std::net::SocketAddr;

use crate::domain::RagError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageMode {
    Memory,
    Postgres,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LlmMode {
    Mock,
    OpenAiCompat,
}

/// Validated runtime configuration loaded fail-fast from environment variables.
#[derive(Debug, Clone, PartialEq)]
pub struct AppConfig {
    pub bind_addr: SocketAddr,
    pub storage_mode: StorageMode,
    pub llm_mode: LlmMode,
    pub database_url: String,
    pub ollama_base_url: String,
    pub embed_model: String,
    pub chat_model: String,
    pub embedding_dimension: usize,
    pub chunk_size: usize,
    pub chunk_overlap: usize,
    pub embed_concurrency: usize,
    pub min_retrieval_score: f32,
}

impl AppConfig {
    pub fn from_env() -> Result<Self, RagError> {
        let bind_raw = env::var("RAG_BIND_ADDR").unwrap_or_else(|_| "0.0.0.0:8200".to_string());
        let bind_addr = bind_raw.parse::<SocketAddr>().map_err(|err| {
            RagError::InvalidConfig(format!("RAG_BIND_ADDR '{bind_raw}' is invalid: {err}"))
        })?;

        let storage_mode = match env::var("RAG_STORAGE_MODE")
            .unwrap_or_else(|_| "memory".to_string())
            .to_lowercase()
            .as_str()
        {
            "memory" => StorageMode::Memory,
            "postgres" => StorageMode::Postgres,
            other => {
                return Err(RagError::InvalidConfig(format!(
                    "RAG_STORAGE_MODE must be 'memory' or 'postgres', got '{other}'"
                )));
            }
        };

        let llm_mode = match env::var("RAG_LLM_MODE")
            .unwrap_or_else(|_| "mock".to_string())
            .to_lowercase()
            .as_str()
        {
            "mock" => LlmMode::Mock,
            "openai" | "ollama" => LlmMode::OpenAiCompat,
            other => {
                return Err(RagError::InvalidConfig(format!(
                    "RAG_LLM_MODE must be 'mock' or 'openai', got '{other}'"
                )));
            }
        };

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

        let embedding_dimension = parse_positive_usize("EMBEDDING_DIMENSION", "768")?;
        let chunk_size = parse_positive_usize("RAG_CHUNK_SIZE", "600")?;
        let chunk_overlap = parse_usize("RAG_CHUNK_OVERLAP", "80")?;
        if chunk_overlap >= chunk_size {
            return Err(RagError::InvalidConfig(
                "RAG_CHUNK_OVERLAP must be smaller than RAG_CHUNK_SIZE".to_string(),
            ));
        }
        let embed_concurrency = parse_positive_usize("RAG_EMBED_CONCURRENCY", "4")?;

        let min_score_raw =
            env::var("RAG_MIN_RETRIEVAL_SCORE").unwrap_or_else(|_| "0.01".to_string());
        let min_retrieval_score = min_score_raw.parse::<f32>().map_err(|_| {
            RagError::InvalidConfig(format!(
                "RAG_MIN_RETRIEVAL_SCORE must be a float, got '{min_score_raw}'"
            ))
        })?;

        Ok(Self {
            bind_addr,
            storage_mode,
            llm_mode,
            database_url,
            ollama_base_url,
            embed_model,
            chat_model,
            embedding_dimension,
            chunk_size,
            chunk_overlap,
            embed_concurrency,
            min_retrieval_score,
        })
    }
}

fn parse_usize(key: &str, default: &str) -> Result<usize, RagError> {
    let raw = env::var(key).unwrap_or_else(|_| default.to_string());
    raw.parse::<usize>()
        .map_err(|_| RagError::InvalidConfig(format!("{key} must be an integer, got '{raw}'")))
}

fn parse_positive_usize(key: &str, default: &str) -> Result<usize, RagError> {
    let value = parse_usize(key, default)?;
    if value == 0 {
        return Err(RagError::InvalidConfig(format!("{key} must be > 0")));
    }
    Ok(value)
}
