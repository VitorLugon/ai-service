# AI Service portfolio case study

## Project overview

AI Service demonstrates typed ticket classification, persistent semantic retrieval, and grounded RAG responses.

## Problem addressed

Support applications need consistent ticket categorization and answers that can be traced to approved articles.

## Implemented solution

A FastAPI service exposes structured ticket classification, single and batch semantic search, and a RAG answer endpoint. Pydantic validates the contracts, and a shared internal API key protects the business endpoints.

## Technology stack

Python, FastAPI, Pydantic, OpenAI Responses and embeddings APIs, Chroma, tiktoken, pytest, Ruff and mypy.

## Architecture

The provider performs inference and embeddings. The application owns context assembly, source attribution, and validation. The offline evaluator uses a separate simulated pipeline. See the [implementation diagram](../README.md#portfolio-architecture).

## Key engineering decisions

Precompute article embeddings, query Chroma with explicitly supplied vectors, and attribute sources in the application. Pin and verify the tokenizer asset before offline checks.

## Technical challenges

Keep search, context assembly, generation, and provider failure handling independently testable. Protect internal routes while supporting credential-free development checks.

## Verified results

PORT-02 recorded 597 offline tests passing and 95.16% coverage with branch measurement. The recorded classification evaluation had 12 synthetic tickets and 11 correct categories, 12 correct priorities, and 11 jointly correct assignments for each tested prompt strategy. The offline RAG evaluator covers 16 synthetic cases and uses simulated retrieval and generation.

## Testing and reliability

Provider doubles, temporary Chroma collections, and focused settings tests support offline validation. CI verifies the tokenizer, runs Ruff and mypy, and enforces the 90% coverage gate.

## Screenshots

Swagger UI was served by the real FastAPI app using a fixture index. The evaluation image displays actual offline CLI output.

- [Swagger endpoint overview](portfolio-assets/openapi-overview.png)

- [Structured ticket classification request and response contract](portfolio-assets/classification-contract.png)

- [RAG answer contract and documented responses](portfolio-assets/rag-contract.png)

- [Executed offline RAG evaluator on 16 synthetic cases with a simulated pipeline](portfolio-assets/offline-evaluation.png)

[Offline evaluator output](portfolio-assets/offline-evaluation.txt)

## Known limitations

The checked-in results describe small synthetic datasets. Production latency and answer quality remain unmeasured. HelpDesk Lite is a planned consumer.

## Future improvements

Broaden the labeled evaluation set, review live RAG measurements under explicit approval, and validate any future consumer contract independently.
