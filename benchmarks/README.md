# Retrieval benchmark

Run from the repository root after installing the AI runtime dependencies:

```bash
cd backend
pip install -r requirements-ai.txt
cd ..
python benchmarks/benchmark_retrieval.py
```

The in-memory runner evaluates a versioned synthetic handbook corpus (20 documents and 44 direct, paraphrased, and terminology-sensitive queries) using local sentence-transformer embeddings. It reports document-level ranking metrics, cold model-load time, query-embedding P50/P95 latency, and writes `latest_results.json`.

This first runner measures semantic retrieval over one vector per document. It does not measure PostgreSQL latency, chunking behavior, or answer correctness, and is not end-to-end RAG accuracy.

## PostgreSQL multi-chunk semantic-vs-hybrid benchmark

After starting the existing local PostgreSQL service and installing the AI dependencies, run from the repository root:

```bash
python benchmarks/benchmark_postgres_retrieval.py
```

Dataset v1.3 expands the same 20 synthetic documents into 60 chunks: one answer-bearing core chunk and two related-topic hard-negative chunks per document. Each query has both document-level and exact answer-bearing chunk-level relevance labels.

The PostgreSQL runner creates session-local temporary tables, builds temporary HNSW and full-text indexes, embeds all chunks, and executes the production hybrid retrieval SQL. It compares three stages: semantic-only vector retrieval, semantic + PostgreSQL full-text retrieval fused with RRF, and hybrid RRF followed by a cross-encoder reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2` by default). The reranker scores each query/candidate-chunk pair jointly and reorders the top 20 hybrid candidates. The API retrieves `max(20, top_k * 4)` candidates, reranks them, and returns the requested `top_k` sources. Before embedding, retrieval, and reranking, a small deterministic query-normalization step expands common incident shorthand (`Sev1`/`Sev-1`, `Sev2`/`Sev-2`, and `Sev3`/`Sev-3`) into `severity one`/`severity two`/`severity three`; the original question is still sent to the answer-generation model. The benchmark applies the same normalization so its measurements match the production query path. Set `RERANKER_MODEL` to select another compatible Sentence Transformers CrossEncoder model. The report contains separate chunk-level and deduplicated document-level ranking metrics for all three stages, per-query top-five chunk/document IDs, database-query P50/P95 latency, cross-encoder inference P50/P95 latency, and model-load/query-embedding latency.

The benchmark does not insert into, update, truncate, or delete any persistent application tables or uploaded documents. Temporary tables disappear when the benchmark connection closes. The production retrieval response now includes the retrieved `chunk_id` so the benchmark can evaluate the exact chunk returned by the same SQL path.

The corpus is deliberately small and synthetic. Cross-encoder inference is measured separately from SQL retrieval; end-to-end API latency also includes embedding and answer generation. Results validate retrieval behavior and provide directional comparisons; they do not establish production accuracy or predict latency at scale. Run multiple times on the same machine before comparing results.


## Conversation-memory quality benchmark

Run from the repository root with Ollama running:

```bash
python benchmarks/benchmark_memory_quality.py
```

The runner uses the synthetic cases in `memory_quality_dataset.json` and the configured local Ollama model (default `llama3.2:1b`). It reports macro memory recall, a known-unsupported-marker rate, per-case retained/omitted fact IDs, and generation latency. The JSON report is written to `memory_quality_results.json` by default; use `--output` to choose another path. Model and endpoint can be configured with `--model` and `--base-url`.

Scoring is deterministic lexical marker matching. It catches known regressions in the curated dataset but cannot detect every paraphrased hallucination or establish semantic correctness. Review generated summaries alongside the metrics. All transcripts are synthetic; this benchmark does not access personal conversations or modify PostgreSQL data.


## End-to-end RAG answer-quality benchmark

Start PostgreSQL and Ollama, and install the AI dependencies. From the repository root, safely index any missing bundled evaluation fixtures, then run the benchmark:

```bash
python benchmarks/prepare_rag_eval_corpus.py
python benchmarks/benchmark_rag_answers.py
```

The preparation script inserts only fixture filenames that are not already indexed. It never updates or deletes existing documents and does not touch conversations. It is safe to rerun; already indexed fixtures are skipped. The benchmark then evaluates all four sample documents across 20 questions.

The runner exercises the same local embedding, PostgreSQL hybrid retrieval, cross-encoder reranking, and Ollama answer-generation functions used by the API. Because the benchmark runs in its own Python process (separate from the API server), it explicitly warms the embedding model, reranker, and Ollama model before starting per-query latency measurements. The report records this one-time `model_warmup_ms` separately from query latency, along with each component's warm-up status. Dataset v1.3 evaluates 20 synthetic questions across four independent policy documents. It covers leave and incident policies, service objectives, on-call escalation, release windows, rollback thresholds, production access, credential rotation, data handling, vulnerability triage, support acknowledgement SLAs, customer updates, and ticket escalation. It retains explicit unsupported-claim checks, an unanswerable sick-leave question, and a cross-section relation check. Each case is scored only against its designated document, while retrieval candidates still compete across the full indexed corpus. It reports answer-fact recall, whether retained facts have supporting cited snippets, known unsupported-claim matches, citation-ID validity, citation precision, abstention accuracy, and per-stage P50/P95 latency after warm-up. The JSON report is written to `rag_answer_quality_results.json`; set `RAG_EVAL_OUTPUT` to change the output path.

The evaluation uses deterministic lexical markers. It is a regression signal, not a semantic truth judge: inspect each generated answer and cited snippet in the report. The benchmark requires the named demo document to be indexed. Retrieval candidates are first produced from the full indexed corpus, as in the application; reranking and scoring then keep only chunks from the demo document. Other indexed files can therefore compete for candidate slots, but their content is not included in the evaluated answers or report.

The runner only reads indexed documents and chunks. It does not upload files, create conversations, or insert, update, delete, truncate, or reset persistent application data. It invokes local embedding, retrieval, reranking, and generation, so model loading and inference can take time.
