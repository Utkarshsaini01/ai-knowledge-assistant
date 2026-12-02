# Atlas — AI Knowledge Assistant

A local-first Retrieval-Augmented Generation (RAG) application for asking questions over PDFs and text files, with grounded answers and source citations.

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
- React chat UI with document library
- Pytest tests and GitHub Actions CI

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

The embedding model downloads on first upload and may take time initially. The cross-encoder reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2` by default) downloads on the first query. Override it with the `RERANKER_MODEL` environment variable if needed.

## API
- `GET /health` — liveness check
- `GET /documents` — list indexed documents
- `POST /documents` — multipart PDF/TXT upload
- `POST /query` — retrieve relevant chunks and generate an answer

Query responses include cross-encoder `rerank_score` values for the selected source chunks and numbered `source_id` values that map to `[Source N]` citations in the answer. If the local model omits citation markers, the API adds a source footer using only the chunks returned by retrieval; it never invents a source identifier.

## Retrieval benchmark

A reproducible synthetic retrieval benchmark is provided in `benchmarks/`. It compares semantic-only, hybrid RRF, and hybrid RRF + cross-encoder reranking using chunk- and document-level metrics, with SQL and reranker latency reported separately. See [benchmark instructions](benchmarks/README.md). The benchmark does not claim end-to-end answer accuracy.

## Cost safety
No AWS resources or paid APIs are required for local development. Embeddings and inference run locally. Use synthetic or public documents for demos.

## Limitations
- Scanned/image-only PDFs need OCR (not included).
- Ollama must be running for answer generation.
- No authentication or multi-tenant isolation; do not expose this MVP publicly with private documents.
- Resume metrics will be added only after reproducible benchmark runs.
