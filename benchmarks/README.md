# Retrieval benchmark

Run from the repository root after installing the AI runtime dependencies:

```bash
cd backend
pip install -r requirements-ai.txt
cd ..
python benchmarks/benchmark_retrieval.py
```

The runner evaluates a versioned synthetic handbook corpus (10 documents and 24 direct/paraphrased queries) using local sentence-transformer embeddings.

It reports macro-averaged Recall@1/3/5, Precision@5, HitRate@5, MRR and nDCG@5, plus per-query first-relevant rank and missed queries. It also reports cold model-load time and query-embedding P50/P95 latency, and writes `latest_results.json`.

The benchmark measures semantic retrieval over the in-memory corpus only. It does not measure PostgreSQL latency, chunking behavior, or answer correctness. It is not end-to-end RAG accuracy. Run multiple times on the same machine, retain the generated report, and record hardware and model details before comparing results or using any figures in a resume.
