# Architecture

## MVP request flow

```text
Browser (React)
    |
    v
FastAPI
    |-- ingestion: PDF/TXT -> extraction -> chunking
    |-- embeddings: text chunks -> local embedding model
    |-- retrieval: question -> embedding -> top-k similarity search
    |-- generation: retrieved context -> LLM adapter
    |
    v
PostgreSQL + pgvector
```

## Design decisions

- **Local-first:** development and evaluation should work without paid cloud resources.
- **Provider abstraction:** keep inference behind an interface so local Ollama and an optional hosted provider can be switched without changing retrieval logic.
- **Traceable answers:** store document identity, filename, page and chunk metadata alongside vectors.
- **Separate evaluation:** measure retrieval quality independently from answer correctness and latency.
- **Safe defaults:** file size limits, content validation, secrets in environment variables, and no public document bucket.

## Planned components

1. Document parser
2. Chunker
3. Embedding service
4. Vector repository
5. Retriever
6. LLM provider
7. Query orchestration service
8. Evaluation runner
