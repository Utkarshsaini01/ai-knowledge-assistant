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
    |-- Ollama grounded answer generation
    |
    v
PostgreSQL + pgvector
```

## Engineering decisions
- Local-first development avoids paid inference APIs and cloud compute.
- Embeddings and generation are executed locally.
- Each chunk retains document ID, filename and page metadata for traceable citations.
- Query responses number retrieved chunks and constrain displayed source citations to that retrieved set; missing model citations receive a transparent source footer.
- Retrieval is independently testable from generation.
- Uploads have a configurable size limit; only PDF and UTF-8 TXT are accepted.
- This MVP has no authentication or tenant isolation; do not expose it with private documents.
