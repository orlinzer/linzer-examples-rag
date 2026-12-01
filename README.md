# linzer-examples-rag

Privacy-First Local RAG / AI Microservice — a production-grade Rust reference project for on-premises, GDPR-compliant document indexing, hybrid retrieval, and grounded question answering with zero external cloud LLM dependencies.

## Architectural Approach: Lightweight `v1` + Pluggable `v2+` Stack

This repository is engineered with **Hexagonal / Trait-Driven Ports & Adapters** from day 1:
- **`v1` (Lightweight Default):** Runs 100% locally on a **low-spec, CPU-only laptop** (`docker compose up`) with minimal containers (thin localhost ingress proxy + Rust API + PostgreSQL/`pgvector` + Ollama) and zero cloud API keys.
- **`v2+` (Production-Scale Roadmap):** Every AI and storage boundary sits behind a clean Rust trait (and OpenAI-compatible HTTP contracts) so industry-standard high-throughput components (`vLLM`, HuggingFace TEI, `Milvus`/`Qdrant`, `Docling`) plug in via adapters, feature flags, and optional Docker Compose profiles without changing core RAG logic.

| Layer / Trait | `v1` Lightweight Default (Laptop-Ready) | `v2+` Planned Production Adapter |
| --- | --- | --- |
| **Toolchain & Layout** | Rust Edition `2024` (stable via `rust-toolchain.toml`, `rust-version = "1.85"`), single crate with hexagonal modules | Feature-gated adapter modules / optional workspace split |
| **API & Minimal UI** | Rust (`axum`, `tokio`, `tracing`) + `utoipa` Swagger (`/docs`) + embedded single-page demo UI (`/`) | Optional standalone SPA / API Gateway integration |
| **`LlmProvider`** | `OpenAiCompatLlmProvider` (`/v1/chat/completions`) → **Ollama** (`qwen2.5:1.5b`, env-configurable) + `MockLlmProvider` (CI) | **`vLLM`** GPU serving profile (`--profile vllm`, zero code change) |
| **`EmbeddingProvider`** | `OpenAiCompatEmbeddingProvider` (`/v1/embeddings`) → **Ollama** (`nomic-embed-text`, **768d**) + `DeterministicMockEmbedder` (CI) | **HuggingFace TEI** (`text-embeddings-inference`) dedicated service (`--profile tei`) |
| **`Reranker`** | `NoOpReranker` (hybrid RRF ranking) | **HuggingFace TEI / Cross-Encoder** reranking stage |
| **`VectorStore`** | `PgVectorHybridStore` — **PostgreSQL + `pgvector`** (`sqlx`, `VECTOR(768)` HNSW + `tsvector` hybrid RRF) | **`MilvusStore`** / **`QdrantStore`** adapters (`--profile milvus` / `--profile qdrant`) |
| **`DocumentParser`** | Pure-Rust parsers (Markdown, TXT, digital PDF via `pdf-extract`) | **`Docling` / `Apache Tika`** extraction sidecar (OCR & complex tables) |
| **Network Isolation** | Air-gapped `rag_internal` (`internal: true`) for API/DB/Ollama + thin localhost ingress proxy (`127.0.0.1:8200`) + `--profile init` model pre-pull | mTLS + Kubernetes `NetworkPolicy` |

## Architecture Overview

```mermaid
flowchart LR
    CLIENT["Browser UI / Swagger / API Client"] -->|"127.0.0.1:8200"| PROXY["Thin Localhost Ingress Proxy"]
    PROXY -->|"HTTP / SSE"| API
    subgraph Internal["rag_internal (Docker internal: true — Zero Outbound Egress)"]
        API["Rust Axum RAG API"] -->|"DocumentParser + PII Redactor"| ING["Ingestion & Chunking Pipeline"]
        ING -->|"EmbeddingProvider"| EMB["Ollama nomic-embed-text 768d v1 / TEI v2+"]
        ING -->|"VectorStore"| PG[("PostgreSQL + pgvector 768d v1 / Milvus or Qdrant v2+")]
        API -->|"Hybrid RRF + Reranker"| PG
        API -->|"LlmProvider /v1"| LLM["Ollama qwen2.5:1.5b v1 / vLLM GPU v2+"]
    end
    PROXY -->|"SSE / JSON + Inline Citations"| CLIENT
```

> **Model Pre-Pull Bootstrap (`--profile init`):** Because `rag-api`, `postgres`, and `ollama` attach exclusively to `rag_internal` (`internal: true`), none of them have a default route to the internet at runtime. An explicit one-shot `--profile init` bootstrap command downloads `nomic-embed-text` and `qwen2.5:1.5b` into the shared Ollama volume once before running the air-gapped stack.

## Planned Crate Layout

```text
├── src/
│   ├── domain/         # Pure RAG pipeline, chunker, PII redactor, citation/refusal logic
│   ├── ports/          # Traits: LlmProvider, EmbeddingProvider, Reranker, VectorStore, DocumentParser
│   ├── adapters/       # OpenAI-compat Ollama client, PgVectorHybridStore, pure-Rust parsers, CI mocks
│   ├── api/            # Axum routes, SSE streaming, utoipa Swagger (/docs), embedded demo UI (/)
│   └── eval/           # CI-safe retrieval evaluation harness (Recall@k, MRR)
├── migrations/         # sqlx PostgreSQL + pgvector (VECTOR(768)) schema migrations
├── rust-toolchain.toml # Stable toolchain + rustfmt & clippy components
└── docker-compose.yml  # Air-gapped v1 stack + --profile init model pre-pull
```

## Local Default Ports

| Service | Default Host Port | Env Override |
| --- | --- | --- |
| Ingress Proxy → RAG API, Swagger & Embedded UI | `8200` (`127.0.0.1`) | `RAG_API_PORT` |
| PostgreSQL (`pgvector`, optional host debug) | `5433` | `RAG_POSTGRES_PORT` |
| Ollama (optional host debug / `init` profile) | `11434` | `OLLAMA_PORT` |
| `vLLM` *(`v2+` GPU profile)* | `8201` | `VLLM_PORT` |
| HuggingFace TEI *(`v2+` embeddings profile)* | `8202` | `TEI_PORT` |
| Milvus / Qdrant *(`v2+` vector DB profile)* | `19530` / `6333` | `MILVUS_PORT` / `QDRANT_PORT` |

## `v1` MVP Scope

- **Idempotent document ingestion (`DocumentParser` trait):** Upload digital PDF (`pdf-extract`), Markdown, and plain text files with content-hash deduplication, cascading GDPR deletion, namespace/department metadata tagging, optional regex PII redaction (emails, IBANs, phone numbers), and structure-aware chunking.
- **Batched embeddings & hybrid retrieval (`EmbeddingProvider` + `VectorStore` traits):** Bounded-concurrency local embedding generation (`nomic-embed-text`, 768d) paired with `pgvector` (`VECTOR(768)`) cosine similarity + PostgreSQL `tsvector` full-text search fused via Reciprocal Rank Fusion (RRF).
- **Grounded generation with citations (`LlmProvider` trait):** JSON and Server-Sent Events (SSE) streaming Q&A via standard OpenAI-compatible `/v1` API (`qwen2.5:1.5b` default) returning inline source citations (`[doc, chunk/page]`) and strict refusal when retrieval confidence is below threshold.
- **Built-in API docs & lightweight UI:** Auto-generated OpenAPI/Swagger UI (`/docs`) plus a zero-dependency embedded demo page (`/`) served directly by Axum (no extra frontend container).
- **Network-enforced privacy:** `rag-api`, `postgres`, and `ollama` run exclusively on `rag_internal` (`internal: true`) with zero outbound egress, fronted by a thin localhost-only reverse proxy (`127.0.0.1:8200`) and an explicit `--profile init` model pre-pull bootstrap.
- **Automated retrieval evaluation harness:** CI-safe golden Q&A benchmark reporting `Recall@k` and MRR using `DeterministicMockEmbedder` and `MockLlmProvider`.

## `v1` Non-Goals (Intentional Boundaries)

- Multi-tenant SSO / OAuth / RBAC user management UI
- OCR for scanned image-only PDFs (planned via `v2+` `DocumentParser` sidecar)
- Agentic web browsing or external tool calling
- Model fine-tuning or Kubernetes GPU orchestration

## Verification, Evaluation & Air-Gap Proof

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --all-targets
cargo run --bin rag-eval
docker compose config --quiet
# With Docker Compose stack running:
./scripts/verify-airgap.sh
```

See [docs/evaluation.md](./docs/evaluation.md) for the golden evaluation harness (`Recall@1 = 1.00`, `Recall@3 = 1.00`, `MRR = 1.00`, `RefusalAccuracy = 1.00`) and air-gap verification proof.

## Status

M4 (Embedded Single-Page Demo UI with SSE Streaming, PII Toggle & GDPR Cascade Delete) complete. Next milestone: M5 (Senior/Lead Docs, Audit & `v1.0.0` Release).
