#!/usr/bin/env bash
set -euo pipefail

# Reproducible network-isolation verification script for linzer-examples-rag.
# Verifies:
#   1. Docker network `linzer-rag_rag_internal` is configured with `Internal: true`
#   2. `rag-api` is reachable locally via the thin localhost ingress proxy (127.0.0.1:8200)
#   3. Outbound public internet egress from `rag-api` is blocked at the Docker network layer

PORT="${RAG_API_PORT:-8200}"
NETWORK_NAME="linzer-rag_rag_internal"

echo "[1/3] Checking Docker network '${NETWORK_NAME}' internal isolation..."
INTERNAL_FLAG="$(docker network inspect "${NETWORK_NAME}" --format '{{.Internal}}')"
if [[ "${INTERNAL_FLAG}" != "true" ]]; then
  echo "FAIL: Expected ${NETWORK_NAME} Internal=true, got '${INTERNAL_FLAG}'"
  exit 1
fi
echo "OK: ${NETWORK_NAME} has Internal=true"

echo "[2/3] Checking localhost ingress proxy health on http://127.0.0.1:${PORT}/healthz..."
curl -fsS "http://127.0.0.1:${PORT}/healthz"
echo ""

echo "[3/3] Proving zero outbound egress from rag-api container..."
if docker compose exec -T rag-api curl -fsS -m 3 https://example.com >/dev/null 2>&1; then
  echo "FAIL: rag-api unexpectedly reached https://example.com!"
  exit 1
fi
echo "OK: Outbound internet egress from rag-api is blocked by Docker network isolation."
