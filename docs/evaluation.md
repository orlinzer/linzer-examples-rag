# Retrieval Evaluation & Air-Gap Verification

## 1. CI-Safe Retrieval Evaluation Harness (`rag-eval`)

The deterministic evaluation binary ([src/bin/rag-eval.rs](../src/bin/rag-eval.rs)) ingests a curated 6-document enterprise corpus (GDPR data residency, HSM key rotation, incident response, payroll/IBAN handling, SLA tiers, and air-gapped deployment) with PII redaction enabled, then evaluates 8 golden cases (6 answerable + 2 out-of-domain refusal checks) using hybrid vector + lexical RRF retrieval.

### How to Reproduce

```bash
cargo run --bin rag-eval
```

### Observed Baseline & CI Quality Gates

| Metric | CI Gate | Observed Result |
| --- | --- | --- |
| `Recall@1` | — | `1.00` (6/6) |
| `Recall@3` | `>= 0.85` | `1.00` (6/6) |
| `MRR` (Mean Reciprocal Rank) | `>= 0.80` | `1.00` |
| `RefusalAccuracy` (unanswerable queries) | `== 1.00` | `1.00` (2/2) |

`cargo run --bin rag-eval` runs automatically in GitHub Actions CI and exits non-zero if any gate regresses.

## 2. Reproducible Air-Gap Network Proof

Once the Compose stack is running (`docker compose up --build -d`), verify that `rag-api` is served locally via `127.0.0.1:8200` while zero outbound public internet egress is enforced at the Docker network layer:

```bash
./scripts/verify-airgap.sh
```

The script checks:
1. `docker network inspect linzer-rag_rag_internal` reports `Internal=true`.
2. `http://127.0.0.1:8200/healthz` responds `200 OK` through the thin Nginx ingress proxy.
3. `docker compose exec -T rag-api curl -m 3 https://example.com` fails (no default route to the internet).
