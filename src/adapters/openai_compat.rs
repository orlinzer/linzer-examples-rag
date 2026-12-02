use std::time::Duration;

use reqwest::Client;
use serde::{Deserialize, Serialize};

use crate::domain::{Citation, QueryResponse, RagError, RetrievedChunk};
use crate::ports::{BoxFuture, EmbeddingProvider, LlmProvider};

/// `OpenAI`-compatible `/v1/embeddings` client targeting Ollama (`nomic-embed-text`) in `v1`
/// and `HuggingFace` TEI or `vLLM` in `v2+` with zero code changes.
#[derive(Debug, Clone)]
pub struct OpenAiCompatEmbeddingProvider {
    client: Client,
    base_url: String,
    model: String,
    dimension: usize,
}

impl OpenAiCompatEmbeddingProvider {
    pub fn new(base_url: &str, model: String, dimension: usize) -> Result<Self, RagError> {
        let client = Client::builder()
            .timeout(Duration::from_secs(60))
            .build()
            .map_err(|err| RagError::EmbeddingError(err.to_string()))?;

        Ok(Self {
            client,
            base_url: base_url.trim_end_matches('/').to_string(),
            model,
            dimension,
        })
    }
}

#[derive(Serialize)]
struct EmbeddingsRequest<'a> {
    model: &'a str,
    input: &'a [String],
}

#[derive(Deserialize)]
struct EmbeddingsResponse {
    data: Vec<EmbeddingItem>,
}

#[derive(Deserialize)]
struct EmbeddingItem {
    embedding: Vec<f32>,
}

impl EmbeddingProvider for OpenAiCompatEmbeddingProvider {
    fn dimension(&self) -> usize {
        self.dimension
    }

    fn embed_batch<'a>(
        &'a self,
        texts: &'a [String],
    ) -> BoxFuture<'a, Result<Vec<Vec<f32>>, RagError>> {
        Box::pin(async move {
            let url = format!("{}/embeddings", self.base_url);
            let response = self
                .client
                .post(&url)
                .json(&EmbeddingsRequest {
                    model: &self.model,
                    input: texts,
                })
                .send()
                .await
                .map_err(|err| {
                    RagError::EmbeddingError(format!("request to {url} failed: {err}"))
                })?;

            if !response.status().is_success() {
                let status = response.status();
                let body = response.text().await.unwrap_or_default();
                return Err(RagError::EmbeddingError(format!(
                    "embedding endpoint returned {status}: {body}"
                )));
            }

            let parsed: EmbeddingsResponse = response
                .json()
                .await
                .map_err(|err| RagError::EmbeddingError(format!("invalid JSON response: {err}")))?;

            Ok(parsed.data.into_iter().map(|item| item.embedding).collect())
        })
    }
}

/// `OpenAI`-compatible `/v1/chat/completions` client targeting Ollama (`qwen2.5:1.5b`) in `v1`
/// and `vLLM` GPU serving in `v2+` with zero code changes.
#[derive(Debug, Clone)]
pub struct OpenAiCompatLlmProvider {
    client: Client,
    base_url: String,
    model: String,
}

impl OpenAiCompatLlmProvider {
    pub fn new(base_url: &str, model: String) -> Result<Self, RagError> {
        let client = Client::builder()
            .timeout(Duration::from_secs(120))
            .build()
            .map_err(|err| RagError::LlmError(err.to_string()))?;

        Ok(Self {
            client,
            base_url: base_url.trim_end_matches('/').to_string(),
            model,
        })
    }
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    temperature: f32,
    messages: Vec<ChatMessage>,
}

#[derive(Serialize)]
struct ChatMessage {
    role: &'static str,
    content: String,
}

#[derive(Deserialize)]
struct ChatResponse {
    choices: Vec<ChatChoice>,
}

#[derive(Deserialize)]
struct ChatChoice {
    message: ChatChoiceMessage,
}

#[derive(Deserialize)]
struct ChatChoiceMessage {
    content: String,
}

impl LlmProvider for OpenAiCompatLlmProvider {
    fn generate<'a>(
        &'a self,
        question: &'a str,
        context: &'a [RetrievedChunk],
    ) -> BoxFuture<'a, Result<QueryResponse, RagError>> {
        Box::pin(async move {
            let mut formatted_context = String::new();
            let mut citations = Vec::with_capacity(context.len());

            for item in context {
                use std::fmt::Write;
                let _ = writeln!(
                    formatted_context,
                    "[doc={}, chunk={}] {}",
                    item.chunk.document_id.0, item.chunk.chunk_index, item.chunk.content
                );
                citations.push(Citation {
                    document_id: item.chunk.document_id.clone(),
                    chunk_id: item.chunk.id.clone(),
                    page_number: item.chunk.page_number,
                });
            }

            let system_prompt = "You are a privacy-first on-premises RAG assistant. Answer ONLY using the provided context chunks. Include inline citations like [doc=<id>, chunk=<index>]. If the context does not contain the answer, clearly refuse.";
            let user_prompt = format!("Context:\n{formatted_context}\nQuestion: {question}");

            let url = format!("{}/chat/completions", self.base_url);
            let response = self
                .client
                .post(&url)
                .json(&ChatRequest {
                    model: &self.model,
                    temperature: 0.1,
                    messages: vec![
                        ChatMessage {
                            role: "system",
                            content: system_prompt.to_string(),
                        },
                        ChatMessage {
                            role: "user",
                            content: user_prompt,
                        },
                    ],
                })
                .send()
                .await
                .map_err(|err| RagError::LlmError(format!("request to {url} failed: {err}")))?;

            if !response.status().is_success() {
                let status = response.status();
                let body = response.text().await.unwrap_or_default();
                return Err(RagError::LlmError(format!(
                    "chat endpoint returned {status}: {body}"
                )));
            }

            let parsed: ChatResponse = response
                .json()
                .await
                .map_err(|err| RagError::LlmError(format!("invalid chat JSON response: {err}")))?;

            let answer = parsed
                .choices
                .into_iter()
                .next()
                .map(|choice| choice.message.content.trim().to_string())
                .filter(|text| !text.is_empty())
                .ok_or_else(|| RagError::LlmError("LLM returned empty response".to_string()))?;

            Ok(QueryResponse {
                answer,
                citations,
                refused: false,
            })
        })
    }
}
