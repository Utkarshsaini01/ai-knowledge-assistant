# Atlas demo walkthrough

This walkthrough uses the synthetic handbook in `samples/demo-handbook.txt`. It contains no personal or company-confidential information.

## Start the app

1. Start PostgreSQL from the repository root:

   ```bash
   docker compose up -d db
   ```

2. Start Ollama and make sure the configured model is available:

   ```bash
   ollama pull llama3.2:1b
   ```

3. In a terminal, start the API:

   ```bash
   cd backend
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements-ai.txt
   uvicorn app.main:app --reload
   ```

4. In another terminal, start the UI:

   ```bash
   cd frontend
   npm install
   npm run dev
   ```

5. Open [http://localhost:5173](http://localhost:5173), upload `samples/demo-handbook.txt`, and wait for indexing to finish.

The first upload/query may take longer while the embedding and cross-encoder models are downloaded. The API uses the local Ollama model configured by `OLLAMA_MODEL`.

## Suggested demo questions

Ask these one at a time and inspect the source references shown under each answer:

| Question | Facts present in the sample handbook |
| --- | --- |
| How much annual leave do employees receive? | 20 paid days per calendar year |
| How early should leave requests be submitted? | At least five business days in advance |
| How should production credentials be stored? | In the approved secrets manager; never in source control |
| What is the severity-one incident response SLA? | Acknowledge within five minutes and notify the incident commander |
| What is required before a production deployment? | Passing CI, an approved pull request, and a rollback plan |
| What should be monitored after release? | Error rate and latency |

The sample intentionally keeps deployment and incident-response requirements in separate statements. This is useful for demonstrating why answers must stay tied to the sentence-level evidence rather than combining unrelated facts.

## A short portfolio walkthrough

1. Upload the sample handbook and show the document library.
2. Ask one question with a concrete requirement and point out its source citation.
3. Ask a follow-up question in the same conversation to demonstrate conversation history.
4. Refresh the page and reopen the conversation from Recent Chats.
5. Show the source preview, then delete the sample document to demonstrate document lifecycle management.

## What this demo does not claim

- It is a local, single-workspace MVP, not a public multi-tenant service.
- Scanned PDFs that contain only images are not OCR-processed.
- Benchmark scores are regression signals; they are not a substitute for human semantic evaluation.
- Do not upload private or sensitive documents to a publicly exposed instance.
