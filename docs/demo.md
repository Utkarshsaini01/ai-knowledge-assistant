# Atlas demo walkthrough

This guide is designed for a short portfolio recording (about 2–3 minutes). Use the synthetic handbook at `samples/demo-handbook.txt`; it contains no personal or company-confidential information.

## Start the app

From the repository root:

1. Start PostgreSQL:

   ```bash
   docker compose up -d db
   ```

2. Start Ollama and make sure the configured model is available:

   ```bash
   ollama pull llama3.2:1b
   ```

   Keep Ollama running in the background.

3. Start the API in a terminal:

   ```bash
   cd backend
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements-ai.txt
   uvicorn app.main:app --reload
   ```

4. Start the UI in a second terminal:

   ```bash
   cd frontend
   npm install
   npm run dev
   ```

5. Open [http://localhost:5173](http://localhost:5173), upload `samples/demo-handbook.txt` in the document library, and wait for indexing to finish.

The first run may take longer while the embedding and cross-encoder models are downloaded and loaded. The API exposes component readiness at `GET /models/status`.

## Suggested questions

Ask these in one conversation:

| Order | Question | Expected evidence |
| --- | --- | --- |
| 1 | How should production credentials be stored? | Use the approved secrets manager; never store credentials in source control |
| 2 | What is required before a production deployment? | Passing CI, an approved pull request, and a rollback plan |
| 3 | What should be monitored after release? | Error rate and latency |
| 4 | What is the company's sick leave policy? | The document does not specify this information |

The first three questions demonstrate evidence-backed answers. The final question demonstrates conservative abstention when the uploaded handbook does not contain the requested policy. The chat UI intentionally stays focused on the question and answer; source metadata and citation checks are retained internally by the API.

## 2–3 minute recording plan

| Time | What to show | Suggested narration |
| --- | --- | --- |
| 0:00–0:15 | Project title and chat UI | “Atlas is a local-first AI knowledge assistant that answers questions over documents using retrieval-augmented generation.” |
| 0:15–0:35 | Upload the synthetic handbook and show it in the document library | “The backend extracts and chunks document text, creates local embeddings, and stores them in PostgreSQL with pgvector.” |
| 0:35–1:15 | Ask questions 1 and 2; show concise answers | “At query time, hybrid vector and full-text retrieval finds candidate evidence. A cross-encoder reranks the candidates before the local model generates an answer.” |
| 1:15–1:35 | Ask question 4 and show the abstention | “When the document does not contain the answer, the assistant avoids guessing and says the information is not specified.” |
| 1:35–2:05 | Show the architecture diagram | “The system uses FastAPI, PostgreSQL, sentence-transformers, a cross-encoder, and Ollama. It runs locally without paid inference APIs.” |
| 2:05–2:30 | Show the benchmark summary in README | “I evaluate answer recall, grounding, unsupported claims, citation quality, abstention, and per-stage latency using a curated synthetic dataset.” |

## Recording checklist

- Use a clean browser window at 100–110% zoom and a 1080p recording.
- Close unrelated tabs, notifications, and terminals.
- Wait for indexing and model warm-up before recording.
- Keep the cursor away from the answer text and avoid long pauses.
- Record the UI first, then capture the architecture diagram and benchmark section as separate short clips.
- Use a calm voiceover; background music is optional.
- Do not show private documents, environment files, API keys, or local machine paths.

## What this demo does not claim

- This is a local, single-workspace MVP, not a public multi-tenant service.
- Scanned/image-only PDFs are not OCR-processed.
- Benchmark scores are regression signals on a small synthetic dataset, not production accuracy guarantees.
- Do not upload private or sensitive documents to a publicly exposed instance.
