# Architecture

```text
React + Vite
    |
    v
FastAPI
    |-- PDF/TXT extraction (PyPDF)
    |-- overlapping text chunking
    |-- local sentence-transformer embeddings (384 dimensions)
    |-- Hybrid retrieval: pgvector cosine-similarity + PostgreSQL English full-text search, fused with reciprocal rank fusion (RRF)
    |-- Load rolling conversation summary + recent turns
    |-- Context-aware query construction for follow-ups
    |-- Background summary refresh for older messages
    |-- Background startup warm-up for embedding, reranker, and Ollama models
    |-- Cross-encoder reranking
    |-- Ollama grounded answer generation with history as context only
    |-- Sentence-level evidence guard against cross-sentence fact blending
    |-- Persist user/assistant turns and source metadata
    |
    v
PostgreSQL + pgvector + conversations
```

## Engineering decisions
- Local-first development avoids paid inference APIs and cloud compute.
- Embeddings and generation are executed locally.
- Local ML and Ollama models are warmed asynchronously after API startup; `GET /models/status` exposes per-component state without blocking liveness checks.
- Each chunk retains document ID, filename and page metadata for traceable citations.
- Query responses retain numbered source metadata for traceability; the chat UI keeps citations inline and does not render every retrieved chunk as a separate source panel.
- Generated answers are instructed to cite only excerpts that directly support each claim; missing citations are not replaced with a blanket list of retrieved chunks.
- Retrieval is independently testable from generation.
- Conversations and messages are stored separately from document records; deleting a conversation cascades only to its messages and leaves indexed documents untouched.
- Deleting a document cascades to its indexed chunks and leaves conversations and other documents untouched.
- Recent conversation turns help resolve follow-up questions, but are never treated as evidence; current retrieved document chunks remain the source of factual citations.
- The conversation summary is updated in a background task after enough older messages accumulate; the latest six messages remain verbatim.
- Summary refresh failures do not fail the current answer. Summaries and recent turns are contextual hints, never evidence.
- Uploads have a configurable size limit; only PDF and UTF-8 TXT are accepted.
- This MVP has no authentication or tenant isolation; do not expose it with private documents.
