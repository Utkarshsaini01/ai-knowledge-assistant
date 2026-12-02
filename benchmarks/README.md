# Retrieval benchmark

Run from the repository root after installing the AI runtime dependencies:

```bash
cd backend
pip install -r requirements-ai.txt
cd ..
python benchmarks/benchmark_retrieval.py
```

The runner evaluates a versioned synthetic handbook corpus (20 documents and 44 direct/paraphrased plus terminology-sensitive queries) using local sentence-transformer embeddings.

It reports macro-averaged Recall@1/3/5, Precision@5, HitRate@5, MRR and nDCG@5, plus per-query first-relevant rank and missed queries. It also reports cold model-load time and query-embedding P50/P95 latency, and writes `latest_results.json`.

The benchmark measures semantic retrieval over the in-memory corpus only. It does not measure PostgreSQL latency, chunking behavior, or answer correctness. It is not end-to-end RAG accuracy. Run multiple times on the same machine, retain the generated report, and record hardware and model details before comparing results or using any figures in a resume.

## PostgreSQL semantic-vs-hybrid benchmark

After starting the existing local PostgreSQL service and installing the AI dependencies, run from the repository root:

```bash
python benchmarks/benchmark_postgres_retrieval.py
```

This second runner loads the same synthetic benchmark corpus into **session-local PostgreSQL temporary tables**, creates temporary HNSW and full-text indexes, and executes the production hybrid retrieval SQL. It compares semantic-only vector ranking against semantic + PostgreSQL full-text ranking fused with RRF, reporting macro ranking metrics and database-query P50/P95 latency. Query embedding latency and cold model-load time are reported separately.

The benchmark does not insert into, update, truncate, or delete any persistent application tables or uploaded documents. Temporary tables disappear when the benchmark connection closes. It requires the local PostgreSQL database configured by `DATABASE_URL` (defaults to the Docker Compose database).

The corpus is deliberately small and synthetic (20 documents, 44 queries). Results are useful for validating SQL integration and directional comparison, not for claiming production retrieval accuracy or predicting latency at scale. Run multiple times on the same machine before comparing results.
