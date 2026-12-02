# linzer-examples-rag

[![CI](https://github.com/orlinzer/linzer-examples-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/orlinzer/linzer-examples-rag/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)

Privacy-First Local RAG / AI Microservice in **Rust (Edition 2024)** — delivering on-premises, GDPR-compliant document ingestion, optional PII redaction, hybrid `pgvector` + full-text RRF retrieval, SSE streaming grounded Q&A with inline citations, and network-enforced zero outbound egress.

---

## Observed Retrieval Quality & Air-Gap Proof

Deterministic CI-safe golden evaluation harness (`cargo run --bin rag-eval`, 6 enterprise compliance/security documents, 8 golden queries):

| Metric | CI Quality Gate | Observed Result |
| --- | --- | --- |
| `Recall@1` | — | **`1.00`** (6/6 answerable ranked #1) |
| `Recall@3` | `>= 0.85` | **`1.00`** (6/6) |
| `MRR` (Mean Reciprocal Rank) | `>= 0.80` | **`1.00`** |
| `RefusalAccuracy` (unanswerable queries) | `== 1.00` | **`1.00`** (2/2 strictly refused) |
| Outbound internet egress (`./scripts/verify-airgap.sh`) | Blocked | **`rag_internal` (`internal: true`) — zero egress** |

---

## Architecture

```mermaid
flowchart LR
    CLIENT["Browser UI (/) / OpenAPI (/docs) / API Client"] -->|"127.0.0.1:8200"| PROXY["Thin Localhost Nginx Ingress Proxy"]
    PROXY -->|"HTTP / SSE (proxy_buffering off)"| API
    subgraph Internal["rag_internal (Docker internal: true — Zero Outbound Egress)"]
        API["Rust Axum RAG API"] -->|"DocumentParser + PII Redactor + SHA-256"| ING["Chunker & Bounded-Concurrency Embedder"]
        ING -->|"EmbeddingProvider (/v1)"| EMB["Ollama nomic-embed-text 768d v1 / TEI v2+"]
        ING -->|"VectorStore"| PG[("PostgreSQL + pgvector 768d v1 / Milvus or Qdrant v2+")]
        API -->|"Hybrid Cosine + tsvector RRF + Reranker"| PG
        API -->|"LlmProvider (/v1)"| LLM["Ollama qwen2.5:1.5b v1 / vLLM GPU v2+"]
    end
    PROXY -->|"SSE / JSON + Inline Citations"| CLIENT
```

### Crate Layout

```text
├── src/
│   ├── domain/          # Pure chunker, regex PII redactor, RRF fusion & RagService orchestrator
│   ├── ports/           # 5 object-safe traits: DocumentParser, EmbeddingProvider, VectorStore, Reranker, LlmProvider
│   ├── adapters/        # PgVectorHybridStore, OpenAI-compat Ollama clients, pure-Rust PDF/MD/TXT parsers, CI mocks
│   ├── api/             # Axum routes, SSE streaming, OpenAPI 3.1 (/docs, /openapi.json) & embedded Demo UI (/)
│   ├── eval/            # Deterministic golden retrieval benchmark (Recall@1, Recall@k, MRR, RefusalAccuracy)
│   └── bin/rag-eval.rs  # CI quality-gate binary
├── migrations/          # PostgreSQL + pgvector VECTOR(768) HNSW + generated tsvector GIN schema
├── docker/nginx/        # Stateless localhost ingress proxy with SSE buffering disabled
├── scripts/             # Reproducible air-gap verification script (verify-airgap.sh)
├── docs/evaluation.md   # Evaluation methodology and air-gap verification guide
└── docker-compose.yml   # Air-gapped v1 stack + --profile init model pre-pull bootstrap
```

---

## Quickstart

### Option 1: Full Air-Gapped Local AI Stack (Docker Compose)
```bash
# 1. One-time online model bootstrap into the shared Ollama volume
docker compose --profile init run --rm ollama-init

# 2. Launch the air-gapped stack (rag-api, postgres+pgvector, ollama on internal: true network)
docker compose up --build -d

# 3. Prove zero outbound egress from rag-api while localhost ingress stays healthy
./scripts/verify-airgap.sh
```

Open in your browser:
- **Embedded Demo UI (Ingest + Live SSE Q&A + GDPR Delete):** `http://127.0.0.1:8200/`
- **OpenAPI 3.1 Docs & Spec:** `http://127.0.0.1:8200/docs` and `http://127.0.0.1:8200/openapi.json`

### Option 2: Zero-Docker Local Run, Tests & Golden Evaluation
```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --all-targets
cargo run --bin rag-eval

# Run locally with in-memory hybrid store + deterministic mock LLM on http://127.0.0.1:8200
cargo run
```

### Default Local Host Ports

| Service | Default Host Port | Env Override |
| --- | --- | --- |
| Localhost Ingress Proxy → RAG API, Docs & Embedded UI | `8200` (`127.0.0.1`) | `RAG_API_PORT` |
| PostgreSQL (`pgvector`, internal-only at runtime) | `5433` | `RAG_POSTGRES_PORT` |
| Ollama (internal-only at runtime; online only via `--profile init`) | `11434` | `OLLAMA_PORT` |
| `vLLM` *(`v2+` GPU profile)* | `8201` | `VLLM_PORT` |
| HuggingFace TEI *(`v2+` embeddings/reranker profile)* | `8202` | `TEI_PORT` |
| Milvus / Qdrant *(`v2+` vector DB profile)* | `19530` / `6333` | `MILVUS_PORT` / `QDRANT_PORT` |

---

## Key Engineering Highlights

- **Network-enforced zero outbound egress:** `rag-api`, `postgres`, and `ollama` attach exclusively to Docker `rag_internal` (`internal: true`), eliminating accidental cloud leaks by construction — verified via `./scripts/verify-airgap.sh`.
- **GDPR-ready ingestion lifecycle:** Pure-Rust Markdown/TXT/PDF (`pdf-extract`) parsing, optional regex PII redaction (emails, IBANs, phone numbers) before indexing, SHA-256 content-hash deduplication (`200 OK` vs `201 Created`), and `ON DELETE CASCADE` document removal (`DELETE /api/v1/documents/{id}`).
- **Hybrid vector + full-text RRF retrieval:** Fuses `pgvector` HNSW cosine similarity (`VECTOR(768)`) with PostgreSQL `tsvector` full-text ranking via Reciprocal Rank Fusion (`k = 60`), catching exact IDs/acronyms alongside semantic matches.
- **Grounded generation with strict refusal:** Enforces inline citations (`[doc, chunk]`) and refuses queries when retrieval confidence falls below `RAG_MIN_RETRIEVAL_SCORE` (`refused: true`), available over both JSON (`POST /api/v1/query`) and Server-Sent Events (`POST /api/v1/query/stream`).
- **Zero-container embedded UI:** Single-page interactive UI (`src/api/ui.html`) compiled directly into the Axum binary via `include_str!`, keeping the `v1` footprint minimal on CPU-only laptops.

---

## Design Decisions & Trade-offs

| Decision | Why | Alternative Rejected | When to Revisit |
| --- | --- | --- | --- |
| Single PostgreSQL + `pgvector` (`VECTOR(768)` + `tsvector`) in `v1` | Transactional consistency between documents, chunks, GDPR cascade deletes, and hybrid RRF in one lightweight container | Running separate Postgres + Milvus/Qdrant + Elasticsearch on day 1 | Plug in `MilvusStore` / `QdrantStore` (`--profile milvus` / `--profile qdrant`) beyond ~10M chunks |
| OpenAI-compatible `/v1` HTTP adapters targeting Ollama (`qwen2.5:1.5b`, `nomic-embed-text`) | Zero-code switch from CPU laptop (`Ollama`) to production GPU (`vLLM`) or `HuggingFace TEI` via `OLLAMA_BASE_URL` | Hard-coding Ollama proprietary `/api/generate` endpoints | Never — OpenAI `/v1` compatibility keeps inference backends portable |
| Air-gapped `internal: true` network + `--profile init` bootstrap + thin Nginx ingress | Enforces zero egress at the kernel/Docker network layer instead of relying on application-level trust | Running containers on default bridge with outbound internet | Migrate to Kubernetes `NetworkPolicy` + mTLS in multi-node clusters |
| Object-safe `BoxFuture` port traits (`Arc<dyn Trait>`) | Allows runtime adapter selection (`RAG_STORAGE_MODE`, `RAG_LLM_MODE`) with zero procedural macro overhead | Static generics on every Axum handler | Only if microsecond-level inlining on the HTTP handler layer were ever bottlenecked (LLM I/O dominates by 1000×) |

---

## Verification & Evaluation

- **Quality Gates:** `cargo fmt --all -- --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test --all-targets` (**7/7 tests**), `cargo run --bin rag-eval` (`Recall@1=1.00`, `Recall@3=1.00`, `MRR=1.00`, `RefusalAccuracy=1.00`), `docker compose config --quiet`, and `docker build`.
- **Details:** See [docs/evaluation.md](./docs/evaluation.md).

---

## Production Roadmap (`v2+` Pluggable Adapters)

| Port Trait | `v1` Lightweight Default (Laptop-Ready) | `v2+` Planned Production Adapter | Activation Mechanism |
| --- | --- | --- | --- |
| `LlmProvider` | `OpenAiCompatLlmProvider` → Ollama (`qwen2.5:1.5b`) | **`vLLM`** GPU serving | `OLLAMA_BASE_URL` + `--profile vllm` |
| `EmbeddingProvider` | `OpenAiCompatEmbeddingProvider` → Ollama (`nomic-embed-text` 768d) | **HuggingFace TEI** dedicated embedding service | `OLLAMA_BASE_URL` + `--profile tei` |
| `Reranker` | `NoOpReranker` (hybrid RRF order) | **HuggingFace TEI / Cross-Encoder** reranker | Pluggable `Reranker` adapter |
| `VectorStore` | `PgVectorHybridStore` (`pgvector` + `tsvector` RRF) | **`MilvusStore`** / **`QdrantStore`** | Cargo feature + `--profile milvus` / `--profile qdrant` |
| `DocumentParser` | Pure-Rust Markdown, TXT & digital PDF (`pdf-extract`) | **`Docling` / `Apache Tika`** OCR & table sidecar | Pluggable `DocumentParser` adapter |

### Explicit `v1` Non-Goals
- Multi-tenant SSO / OAuth / RBAC user management UI
- OCR for scanned image-only PDFs (deferred to `v2+` sidecar)
- Agentic web browsing or external tool calling
- Model fine-tuning or Kubernetes GPU orchestration
