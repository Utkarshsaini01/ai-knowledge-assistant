# Atlas — Local-First AI Knowledge Assistant

![Project checks](https://github.com/Utkarshsaini01/ai-knowledge-assistant/actions/workflows/tests.yml/badge.svg?branch=main)

[Architecture](docs/architecture.md) · [Demo walkthrough](docs/demo.md) · [Benchmark methodology](benchmarks/README.md)

Atlas is a local-first Retrieval-Augmented Generation (RAG) application for asking questions over PDF and text documents. It combines PostgreSQL hybrid retrieval, cross-encoder reranking, and local LLM generation to produce concise, evidence-grounded answers. The chat interface stays focused on the conversation; source metadata and citation checks remain available internally through the API and evaluation pipeline.

## Why this project

A useful document assistant needs more than a prompt sent to an LLM. It must retrieve relevant evidence, rank it, keep generated claims tied to that evidence, handle multi-turn questions without treating chat history as proof, and abstain when the indexed documents do not contain the answer.

Atlas implements and tests that end-to-end workflow locally, without paid inference APIs or cloud infrastructure.

## Core capabilities

- **Document ingestion:** PDF and UTF-8 TXT extraction, overlapping chunking, page metadata, and 384-dimensional local embeddings.
- **Hybrid retrieval:** PostgreSQL full-text search and pgvector cosine similarity, combined using reciprocal rank fusion (RRF).
- **Reranking:** Cross-encoder scoring of retrieved query/chunk pairs before selecting context for generation.
- **Grounded generation:** Local Ollama inference with sentence-level evidence checks, citation attribution, and conservative fallback/abstention behavior.
- **Conversation continuity:** PostgreSQL-backed conversations, contextual follow-up retrieval, rolling summaries, and recent verbatim turns. Conversation history is context, never factual evidence.
- **Lifecycle APIs:** Upload and delete documents; create, list, load, and delete conversations.
- **Operational visibility:** Health and model warm-up status endpoints, with embedding, reranker, and Ollama warm-up performed asynchronously after API startup.
- **Evaluation:** Automated tests plus synthetic retrieval, conversation-memory, and end-to-end answer-quality benchmarks.

## Architecture

The high-level data flow and key engineering decisions are documented in [docs/architecture.md](docs/architecture.md).

## Tech stack

| Layer | Technologies |
| --- | --- |
| Frontend | React, Vite |
| API | Python, FastAPI |
| Persistence and retrieval | PostgreSQL, pgvector, PostgreSQL full-text search |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 |
| Reranking | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| Local generation | Ollama (default model: llama3.2:1b) |
| Quality | Pytest, GitHub Actions, synthetic benchmark datasets |

## Run locally

### Requirements

- Python 3.11+
- Node.js 18+
- Docker with Docker Compose
- Ollama

### 1. Start PostgreSQL

From the repository root:

```bash
docker compose up -d db
```

### 2. Start Ollama

Install Ollama, then pull the default model:

```bash
ollama pull llama3.2:1b
```

Keep the Ollama service running.

### 3. Start the backend

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-ai.txt
uvicorn app.main:app --reload
```

### 4. Start the frontend

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open [http://localhost:5173](http://localhost:5173). The API documentation is available at [http://localhost:8000/docs](http://localhost:8000/docs).

Upload a synthetic PDF or TXT file through the document library to start asking questions. For a repeatable walkthrough and suggested questions, see [docs/demo.md](docs/demo.md).

### Model configuration

The embedding model, cross-encoder reranker, and Ollama model are warmed in a background thread after API startup. The API can start serving while warm-up is in progress.

- `GET /models/status` reports each component's state.
- `MODEL_WARMUP_ON_STARTUP=false` disables automatic warm-up.
- `EMBEDDING_MODEL`, `RERANKER_MODEL`, and `OLLAMA_MODEL` override the defaults.
- `OLLAMA_BASE_URL` can point to a different local Ollama endpoint.

## API overview

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Liveness check |
| `GET /models/status` | Embedding, reranker, and Ollama warm-up status |
| `GET /documents` | List indexed documents |
| `POST /documents` | Upload and index a PDF/TXT document |
| `DELETE /documents/{id}` | Delete a document and its chunks |
| `POST /conversations` | Create a conversation |
| `GET /conversations` | List saved conversations |
| `GET /conversations/{id}` | Load a conversation and its messages |
| `DELETE /conversations/{id}` | Delete one conversation and its messages |
| `POST /query` | Retrieve evidence and generate an answer |

Query responses include the answer, conversation ID, and numbered source metadata. The UI intentionally presents a clean question-and-answer experience without exposing source filenames, page numbers, or citation markers. Citation and evidence checks remain internal to the backend and evaluation workflow.

## End-to-end answer-quality evaluation

The repository includes four synthetic policy documents and a 20-case answer-quality dataset (v1.3). With PostgreSQL and Ollama running, install the backend AI dependencies and run from the repository root:

```bash
cd backend
pip install -r requirements-ai.txt
cd ..
python benchmarks/prepare_rag_eval_corpus.py
python benchmarks/benchmark_rag_answers.py
```

### Latest recorded result

<sub>Dataset v1.3 · 20 synthetic questions · run recorded 5 Dec 2026 · local machine results</sub>

| Metric | Result |
| --- | ---: |
| Answer-fact recall | **94.44%** |
| Grounded fact rate | **100%** |
| Unsupported fact rate | **0%** |
| Citation validity | **100%** |
| Citation precision | **100%** |
| Abstention accuracy | **100%** |

Warm per-query latency:

| Stage | P50 | P95 |
| --- | ---: | ---: |
| Embedding | 9.87 ms | 12.34 ms |
| Hybrid retrieval | 21.14 ms | 28.19 ms |
| Cross-encoder reranking | 15.45 ms | 26.32 ms |
| Answer generation | 275.39 ms | 530.63 ms |
| **End-to-end** | **325.49 ms** | **638.72 ms** |

The one-time model warm-up was approximately 13.1 seconds and is reported separately from per-query latency.

These results are regression measurements on a small, curated synthetic dataset—not production accuracy claims or a guarantee of performance on arbitrary documents. Answer recall is below 100%, so some expected facts were omitted in the recorded run. See [benchmark methodology and limitations](benchmarks/README.md), and inspect generated answers and evidence in the JSON report before comparing runs.

## Cost and safety

- No paid APIs, cloud services, or AWS resources are required for local development.
- Embeddings, reranking, and generation run locally.
- Use synthetic or public documents for demos.

## Current limitations

- Scanned/image-only PDFs are not OCR-processed.
- Ollama must be running for answer generation.
- This is a single-workspace MVP with no authentication or multi-tenant isolation. Do not expose it publicly with private documents.
- Conversation summaries are contextual memory, not a verified knowledge store; current retrieved document chunks remain the source of factual answers.
- Benchmark scores use deterministic lexical markers and should be treated as regression signals, not semantic truth judgments.
