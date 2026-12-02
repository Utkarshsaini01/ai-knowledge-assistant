# Retrieval benchmark

Run from the repository root after installing the AI runtime dependencies:

```bash
cd backend
pip install -r requirements-ai.txt
cd ..
python benchmarks/benchmark_retrieval.py
```

The runner uses a versioned synthetic handbook corpus and local sentence-transformer embeddings. It reports Recall@5, MRR, cold model-load time, and query-embedding P50/P95 latency. It writes `latest_results.json`.

The current benchmark measures semantic retrieval only; it does not measure database latency or answer correctness. Do not present it as end-to-end RAG accuracy. Record hardware and repeat runs before using any result in a resume.
