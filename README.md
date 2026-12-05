# Atlas — AI Knowledge Assistant

![Project checks](https://github.com/Utkarshsaini01/ai-knowledge-assistant/actions/workflows/tests.yml/badge.svg?branch=main)

[Architecture](docs/architecture.md) · [Demo walkthrough](docs/demo.md)

A local-first Retrieval-Augmented Generation (RAG) application for asking questions over PDFs and text files, with concise, evidence-grounded answers and internally traceable citations.

## MVP features
- FastAPI document upload and query APIs
- PDF and UTF-8 TXT extraction
- Overlapping chunking with page metadata
- Local sentence-transformer embeddings (384 dimensions)
- PostgreSQL + pgvector cosine-similarity retrieval with full-text hybrid RRF
- Deterministic query normalization for common incident-severity shorthand
- Cross-encoder reranking of retrieved chunks before answer generation
- Local LLM generation through Ollama
- Source references returned with answers
- React chat UI with document library, document deletion, and deletable persistent conversation sidebar
- Clean question-and-answer chat UI that hides source names, page numbers, and citation markers from end users
- PostgreSQL-backed conversation history with source-citation preservation
- Context-aware multi-turn retrieval and answer generation
- Rolling Ollama-generated conversation summaries with recent verbatim turns
- Synthetic conversation-memory quality dataset and local Ollama evaluation runner
- End-to-end RAG answer evaluation for answer facts, evidence-grounded citations, unsupported claims, and abstention
- Conservative sentence-level evidence checks to reject claims that blend unrelated facts from separate source sentences
- Pytest tests and GitHub Actions CI

## Demo walkthrough

See [`docs/demo.md`](docs/demo.md) for a repeatable local demo using the synthetic handbook, suggested questions, and a short portfolio walkthrough.

## Run locally
Requirements: Python 3.11+, Node.js 18+, Docker and Ollama.

1. Start PostgreSQL: `docker compose up -d db`
2. Install Ollama and pull a small model: `ollama pull llama3.2:1b`
3. Backend:
   ```bash
   cd backend
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements-ai.txt
   uvicorn app.main:app --reload
   ```
4. Frontend (new terminal):
   ```bash
   cd frontend
   npm install
   npm run dev
   ```
5. Open http://localhost:5173. API docs: http://localhost:8000/docs.

On backend startup, the embedding model, cross-encoder reranker, and configured Ollama model are warmed in a background thread. The API starts serving immediately while warm-up runs. Check `GET /models/status` to see each component's state (`pending`, `warming`, `ready`, `failed`, or `unavailable`). If Ollama is offline, the API still starts and reports a partial warm-up; generation requests will return the normal Ollama-unavailable error. Set `MODEL_WARMUP_ON_STARTUP=false` to disable automatic warm-up and load models on demand. Override model names with `EMBEDDING_MODEL`, `RERANKER_MODEL`, and `OLLAMA_MODEL`.

## API
- `GET /health` — liveness check
- `GET /models/status` — background embedding, reranker, and Ollama warm-up status
- `GET /documents` — list indexed documents
- `POST /documents` — multipart PDF/TXT upload
- `DELETE /documents/{id}` — delete a document and its indexed chunks
- `POST /conversations` — create a conversation
- `GET /conversations` — list saved conversations
- `GET /conversations/{id}` — load saved messages
- `DELETE /conversations/{id}` — delete one conversation and its messages without affecting documents
- `POST /query` — retrieve relevant chunks and generate an answer; optionally pass `conversation_id` to continue a conversation

Query responses include `conversation_id`, cross-encoder `rerank_score` values for the selected source chunks, and numbered `source_id` values that map to `[Source N]` citations in the answer. Conversation turns and source metadata are stored in PostgreSQL. Recent turns and a rolling summary are included as context for follow-up retrieval and answer generation; they are context, not evidence, and factual answers must still cite currently retrieved document chunks. Once enough older messages accumulate, a background task summarizes them and retains the latest six messages verbatim. Summary refresh failures do not fail the user's answer. The API and conversation history retain numbered source metadata for citation traceability and evaluation, while the chat dashboard presents a clean question-and-answer experience without exposing retrieved source names, page numbers, or citation markers. Citation and evidence checks remain internal to the backend. The API does not attach a blanket source footer when the model omits citations.

## Retrieval benchmark

A reproducible synthetic retrieval benchmark is provided in `benchmarks/`. It compares semantic-only, hybrid RRF, and hybrid RRF + cross-encoder reranking using chunk- and document-level metrics, with SQL and reranker latency reported separately. See [benchmark instructions](benchmarks/README.md). The benchmark does not claim end-to-end answer accuracy.

## Conversation-memory quality benchmark

Run the synthetic memory-quality evaluation against your local Ollama model:

```bash
python benchmarks/benchmark_memory_quality.py
```

The runner uses synthetic conversations (no personal data), scores retention of explicitly stated goals/preferences/constraints/decisions, checks for selected known unsupported-claim markers, records per-case generation latency, and writes `memory_quality_results.json`. Override the model, Ollama URL, timeout, or output path with `--model`, `--base-url`, `--timeout`, and `--output`. Scoring uses deterministic lexical markers and is a regression signal, not a semantic truth judge or production accuracy measurement. The benchmark does not modify PostgreSQL or the uploaded-document corpus.

## Cost safety
No AWS resources or paid APIs are required for local development. Embeddings and inference run locally. Use synthetic or public documents for demos.

## Limitations
- Scanned/image-only PDFs need OCR (not included).
- Ollama must be running for answer generation.
- No authentication or multi-tenant isolation; conversations and documents share one local workspace. Do not expose this MVP publicly with private documents.
- Conversation summaries are compact contextual memory, not a verified knowledge store; current retrieved document chunks remain the source of truth.
- Resume metrics will be added only after reproducible benchmark runs.


## End-to-end RAG answer-quality evaluation

The repository includes four synthetic policy documents and a 20-case evaluation dataset (v1.3). Start PostgreSQL and Ollama, install the backend AI dependencies, then run these commands from the repository root:

```bash
cd backend
pip install -r requirements-ai.txt
cd ..
python benchmarks/prepare_rag_eval_corpus.py
python benchmarks/benchmark_rag_answers.py
```

The preparation step is idempotent: it inserts only missing bundled fixtures and never updates or deletes existing documents or conversations. The evaluation exercises the production embedding, PostgreSQL hybrid retrieval, cross-encoder reranking, and Ollama generation path. It reports answer-fact recall, evidence grounding, unsupported-claim matches, citation validity/precision, abstention accuracy, and per-stage P50/P95 latency after model warm-up. See [benchmark instructions](benchmarks/README.md).

Scores use deterministic lexical markers and are regression signals, not semantic truth judgments or production accuracy claims. Inspect generated answers and cited snippets in the JSON report. The runner reads the indexed corpus and does not mutate persistent application data. Do not put benchmark metrics on a resume until you have run the full evaluation locally and reviewed the report.
