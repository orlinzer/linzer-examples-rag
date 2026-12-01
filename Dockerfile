FROM rust:1.88-slim-bookworm AS builder

WORKDIR /app

COPY Cargo.toml Cargo.lock rust-toolchain.toml ./
COPY src ./src
COPY migrations ./migrations

RUN cargo build --release --locked

FROM debian:bookworm-slim AS runtime

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system raguser \
    && useradd --system --gid raguser --no-create-home raguser

WORKDIR /app

COPY --from=builder /app/target/release/linzer-rag /usr/local/bin/linzer-rag
COPY --from=builder /app/migrations /app/migrations

USER raguser

ENV RAG_BIND_ADDR=0.0.0.0:8200
EXPOSE 8200

HEALTHCHECK --interval=15s --timeout=3s --start-period=5s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8200/healthz || exit 1

ENTRYPOINT ["/usr/local/bin/linzer-rag"]
