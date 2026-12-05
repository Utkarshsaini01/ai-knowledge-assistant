# Architecture

Atlas separates document ingestion, evidence retrieval, answer generation, and conversation persistence. All inference components run locally; PostgreSQL stores documents, chunk embeddings, and conversation data.

## System overview

```mermaid
flowchart TD
    UI["React + Vite chat UI"] --> API["FastAPI"]
    API --> INGEST["Document ingestion"]
    INGEST --> EXTRACT["PDF / UTF-8 TXT extraction"]
    EXTRACT --> CHUNK["Overlapping chunking + page metadata"]
    CHUNK --> EMBED["Local sentence-transformer embeddings"]
    EMBED --> DB[("PostgreSQL + pgvector")]

    UI --> QUERY["POST /query"]
    QUERY --> HISTORY["Load recent turns + rolling summary"]
    HISTORY --> CONTEXT["Contextualize follow-up query"]
    CONTEXT --> QEMBED["Query embedding"]
    QEMBED --> HYBRID["Hybrid retrieval"]
    HYBRID --> VECTOR["pgvector cosine similarity"]
    HYBRID --> FTS["PostgreSQL full-text search"]
    VECTOR --> RRF["Reciprocal rank fusion"]
    FTS --> RRF
    RRF --> RERANK["Cross-encoder reranking"]
    RERANK --> SELECT["Top evidence chunks"]
    SELECT --> LLM["Local Ollama generation"]
    HISTORY -. "context only, not evidence" .-> LLM
    LLM --> GUARD["Evidence, citation and answer checks"]
    GUARD --> SAVE["Persist answer + source metadata"]
    SAVE --> DB
    SAVE --> RESPONSE["Answer + conversation ID + source metadata"]
    RESPONSE --> UI
    SAVE -. "background refresh" .-> SUMMARY["Rolling conversation summary"]
    SUMMARY --> DB
```

## Request flows

### 1. Document ingestion

1. The client uploads a PDF or UTF-8 TXT file through the FastAPI document endpoint.
2. The backend extracts text (preserving PDF page numbers), then splits it into overlapping chunks.
3. Each chunk is embedded using `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions).
4. PostgreSQL stores document metadata, chunk text, page metadata, and vectors through pgvector.

### 2. Question answering

1. The backend loads recent conversation turns and the rolling summary, if the request continues an existing conversation.
2. It builds a contextual retrieval query so follow-up questions can resolve references from the conversation. History is context only and is never treated as factual evidence.
3. The query is embedded locally. PostgreSQL retrieves candidates using vector similarity and full-text search; reciprocal rank fusion combines the two ranked lists.
4. A cross-encoder scores query/chunk pairs and reranks the candidate set. The highest-ranked chunks are passed to generation.
5. Ollama generates a concise answer from the retrieved excerpts. Backend checks validate evidence/citation attribution and detect several known incomplete, unsupported, or out-of-scope answer patterns. When generated output fails those checks, a conservative extractive fallback or abstention is used.
6. The answer, conversation turn, and numbered source metadata are persisted. Older turns can be summarized asynchronously while the latest six messages remain verbatim.

### 3. User interface and traceability

The React chat UI intentionally shows a clean question-and-answer conversation. It does not expose source filenames, page numbers, citation markers, or a retrieved-chunks panel. The API retains numbered source metadata so evidence attribution can be inspected by tests and evaluation tooling.

## Main components

| Component | Responsibility |
| --- | --- |
| React + Vite | Document library, chat experience, and conversation history |
| FastAPI | Upload/query endpoints, orchestration, validation, and persistence |
| Sentence Transformers | Local text embeddings and cross-encoder reranking |
| PostgreSQL + pgvector | Document/chunk storage, vector similarity, full-text search, conversations |
| Ollama | Local answer generation and conversation summarization |

## Engineering decisions

- **Local-first execution:** no paid inference APIs or cloud compute are needed for local development.
- **Hybrid retrieval:** vector similarity supports semantic matching; PostgreSQL full-text search adds lexical matching. RRF fuses their rankings before reranking.
- **Reranking after retrieval:** the cross-encoder evaluates each query/candidate pair jointly rather than relying only on independent embedding similarity.
- **Evidence remains separate from conversation context:** recent turns and summaries help interpret follow-ups but cannot support factual claims.
- **Sentence-level evidence checks:** known cross-sentence blending and citation-attribution failure patterns are guarded before returning an answer.
- **Conservative behavior:** if the retrieved evidence does not establish an answer, the system can abstain rather than inventing a policy.
- **Asynchronous model warm-up:** embedding, reranker, and Ollama readiness are tracked separately through `GET /models/status`; startup liveness does not wait for all models.
- **Independent lifecycle:** deleting a document removes its chunks but does not delete conversations; deleting a conversation removes its messages but leaves indexed documents untouched.

## Operational boundaries

- This is a local, single-workspace MVP; authentication and tenant isolation are not implemented.
- Scanned/image-only PDFs are not OCR-processed.
- Ollama must be available for answer generation.
- The answer-quality benchmark uses a small synthetic dataset and deterministic lexical scoring. It is a regression signal, not a semantic truth judge or a production accuracy guarantee.
