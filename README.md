# AI Service

AI Service is an internal FastAPI backend for support-ticket triage and knowledge-base answers. It gives applications a typed API for classification, semantic retrieval and retrieval-augmented generation (RAG).

## Implemented

| Endpoint | Behavior |
| --- | --- |
| `GET /health`, `GET /ready` | Process health and application readiness |
| `GET /internal/ping` | Internal API-key check |
| `POST /internal/tickets/classify` | OpenAI Responses API structured output, parsed with Pydantic into category, priority, summary and tags |
| `POST /internal/knowledge/search`, `POST /internal/knowledge/search/batch` | Top-k cosine retrieval from a local Chroma collection, with optional category filtering and batch query embeddings |
| `POST /internal/rag/answer` | Retrieves relevant articles, builds a bounded context, generates an answer and returns application-controlled source attribution |

FastAPI routes delegate to services for provider calls and orchestration. The embedding service validates response indices, vector counts, dimensions and finite values. Article embeddings are indexed explicitly and reused for queries. An in-memory vector index supports tests and evaluation. The RAG pipeline keeps retrieval, context assembly and generation independently testable.

Internal routes require `X-API-Key`. The service compares keys in constant time and maps provider timeouts, rate limits, refusals and invalid responses to application-level errors. OpenAPI documents the request and error contracts.

## Stack and local setup

Python 3.12, FastAPI, Pydantic, OpenAI Python SDK and Chroma. On Windows, run from the repository root:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
# Set INTERNAL_API_KEY in .env before calling protected routes.
powershell -ExecutionPolicy Bypass -File scripts\dev.ps1
```

Open `http://127.0.0.1:8000/docs` for Swagger UI. Health checks and application tests require no OpenAI API key. Token-counting tests use the real `tiktoken` encoding from a verified local cache. Live classification, embeddings and generation require `OPENAI_API_KEY`. Before using search or RAG, activate the virtual environment and run `python -m scripts.index_knowledge_base` to index the synthetic articles. The indexing command and live provider operations can incur usage charges.

## Testing and evaluation

Prepare and verify the tokenizer cache after installing dependencies.

```text
python -m scripts.prepare_tokenizer_cache --download
python -m scripts.prepare_tokenizer_cache
python -m pytest
python -m ruff check .
python -m ruff format --check .
python -m mypy app
python -m scripts.evaluate_rag_offline
```

The one-time download retrieves a public tokenizer asset. For an offline machine, transfer the asset and run `python -m scripts.prepare_tokenizer_cache --from-file <path>`. The script verifies the upstream SHA-256 before installing it. Use the same `TIKTOKEN_CACHE_DIR` for preparation and tests if you set a custom location.

Pytest uses provider doubles and temporary local Chroma collections. Coverage includes branches and enforces a 90% gate. GitHub Actions runs the lint, formatting, type and coverage checks on pushes and pull requests targeting `main`, and supports manual runs.

The [recorded classification evaluation](reports/ticket-classification-evaluation.json) compared `zero_shot`, `one_shot` and `few_shot` with `gpt-5-mini` on the same 12 labeled synthetic tickets. All three strategies matched 11/12 categories (91.67%), 12/12 priorities (100%) and both labels on 11/12 tickets (91.67%). One MFA ticket exposed a category boundary. This small benchmark measures prompt behavior on its fixture set. The configured baseline is `one_shot`.

Retrieval evaluation measures Hit Rate@k, Recall@k and mean reciprocal rank on 18 labeled synthetic queries over 12 synthetic articles. The offline RAG evaluator uses 16 cases and a fake pipeline to check retrieval, source attribution, keyword coverage and refusals. The recorded live RAG sample covers 3 of those 16 cases. These experiments provide development baselines. Production quality, latency and reliability remain unmeasured.

## Status and technical documentation

The RAG feature branch contains the service implementation. HelpDeskLite remains a proposed consumer. Chroma persistence is local, and the included data is synthetic. Set `ENVIRONMENT` explicitly and configure a strong `INTERNAL_API_KEY` before deployment. A blank key is rejected. The public default is accepted only in development.

- [Architecture](docs/architecture.md) and [engineering decisions](docs/decisions/)
- [Evaluation methodology and results](docs/evaluation.md) and [RAG evaluation](docs/rag-evaluation.md)
- [Technical reference and milestone walkthrough](docs/technical-reference.md)

## Portfolio evidence

PORT-02 recorded 597 offline tests passing and 95.16% coverage with branch measurement. The recorded classification evaluation had 12 synthetic tickets and 11 correct categories, 12 correct priorities, and 11 jointly correct assignments for each tested prompt strategy. The offline RAG evaluator covers 16 synthetic cases and uses simulated retrieval and generation.

The checked-in results describe small synthetic datasets. Production latency and answer quality remain unmeasured. HelpDesk Lite is a planned consumer.

[Read the case study and screenshot inventory](docs/portfolio-case-study.md).

![Swagger endpoint overview](docs/portfolio-assets/openapi-overview.png)

## Portfolio architecture

```mermaid
flowchart LR
  Client[Internal client] --> API[FastAPI and Pydantic contracts]
  API --> Auth[Internal API-key check]
  Auth --> Classify[Structured ticket classification]
  Auth --> Search[Embedding search and RAG orchestration]
  Classify --> Responses[OpenAI Responses API]
  Search --> Embed[OpenAI embeddings API]
  Search --> Chroma[(Local persistent Chroma)]
  Search --> Context[Bounded context and source attribution]
  Context --> Responses
  Articles[Synthetic knowledge articles] --> Index[Indexing CLI]
  Index --> Embed
  Index --> Chroma
  Fixtures[Synthetic evaluation cases] --> Eval[Offline evaluator with simulated pipeline]
  CI[Verified tokenizer, Ruff, mypy and pytest] --> API
  HelpDesk[HelpDesk Lite integration planned] -.-> Client
```
