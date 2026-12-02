# AI Knowledge Assistant

A local-first Retrieval-Augmented Generation (RAG) assistant for asking questions over your documents, with source citations and reproducible evaluation.

## MVP goals
- Upload PDF and TXT files
- Extract text and split it into overlapping chunks
- Generate local embeddings
- Retrieve relevant chunks with vector similarity
- Generate grounded answers through a swappable LLM adapter
- Return document and page references with answers
- Measure retrieval quality and query latency with a labelled benchmark set

## Stack
- **API:** Python, FastAPI, Pydantic
- **UI:** React, Vite, Tailwind CSS (coming next)
- **Storage:** PostgreSQL + pgvector
- **Embeddings:** sentence-transformers (local)
- **Inference:** Ollama locally; optional hosted provider adapter
- **Tests:** Pytest, HTTPX
- **Local environment:** Docker Compose

## Quick start
Requirements: Python 3.11+ and Docker (only needed for PostgreSQL).

```bash
git clone https://github.com/Utkarshsaini01/ai-knowledge-assistant.git
cd ai-knowledge-assistant
python -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
uvicorn app.main:app --app-dir backend --reload
```

Open http://localhost:8000/docs.

Run tests:
```bash
cd backend
pytest
```

## Cost and security
- No AWS resources are created or required.
- The initial MVP is designed for local development.
- No paid LLM API is required for initial ingestion/retrieval work.
- Never commit API keys, database passwords, private documents, or `.env` files.
- Use synthetic or public documents for demos and evaluation.

## Project status
This repository is an actively developed MVP. Features are marked complete only after implementation and tests are added. Benchmark numbers will be published with the dataset and command used to reproduce them; no unmeasured performance claims are made.

## Roadmap
- [x] Initial FastAPI skeleton and health endpoint
- [x] Pytest smoke test
- [ ] PDF/TXT ingestion
- [ ] Chunking and metadata persistence
- [ ] Embedding generation
- [ ] pgvector retrieval
- [ ] Grounded answer generation
- [ ] Source citations
- [ ] Labelled retrieval benchmark
- [ ] Query latency and cost report
- [ ] React user interface
