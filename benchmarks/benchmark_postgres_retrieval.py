import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKEND_ROOT = ROOT.parent / "backend"
sys.path.insert(0, str(BACKEND_ROOT))

from pgvector import Vector

from app.main import (
    RERANKER_MODEL,
    cross_encoder_model,
    db,
    embed,
    embedding_model,
    normalize_query_for_retrieval,
    rerank_sources,
    retrieve_with_cursor,
)
from app.evaluation import evaluate_ranking, mean_metrics, percentile

DATASET = json.loads((ROOT / "benchmark_dataset.json").read_text(encoding="utf-8"))
TOP_K = 5
CANDIDATE_K = 20
REPEATS = 5
CUTOFFS = (1, 3, 5)
METRIC_NAMES = (
    "recall_at_1",
    "recall_at_3",
    "recall_at_5",
    "precision_at_5",
    "hit_rate_at_5",
    "reciprocal_rank",
    "ndcg_at_5",
)

SEMANTIC_SQL = """
    SELECT c.id, d.id
    FROM document_chunks c
    JOIN documents d ON d.id = c.document_id
    ORDER BY c.embedding <=> %s
    LIMIT %s
"""


def validate_dataset():
    docs = DATASET["documents"]
    queries = DATASET["queries"]
    if not docs or not queries:
        raise ValueError("Benchmark dataset must contain documents and queries")

    document_ids = {doc["id"] for doc in docs}
    chunk_ids = set()
    for doc in docs:
        if len(doc.get("chunks", [])) < 2:
            raise ValueError(f"Document {doc['id']} must contain multiple chunks")
        for chunk in doc["chunks"]:
            if chunk["id"] in chunk_ids:
                raise ValueError(f"Duplicate chunk ID: {chunk['id']}")
            chunk_ids.add(chunk["id"])

    for query in queries:
        unknown_docs = set(query["relevant_document_ids"]) - document_ids
        unknown_chunks = set(query["relevant_chunk_ids"]) - chunk_ids
        if unknown_docs or unknown_chunks:
            raise ValueError(
                f"Unknown relevance labels for query {query['question']!r}: "
                f"documents={sorted(unknown_docs)}, chunks={sorted(unknown_chunks)}"
            )


def create_isolated_benchmark_tables(cur):
    """Create session-local tables that shadow, but never modify, app tables."""
    cur.execute("""
        CREATE TEMP TABLE documents (
            id TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            content_type TEXT NOT NULL DEFAULT 'text/plain'
        ) ON COMMIT PRESERVE ROWS
    """)
    cur.execute("""
        CREATE TEMP TABLE document_chunks (
            id BIGSERIAL PRIMARY KEY,
            document_id TEXT NOT NULL REFERENCES documents(id),
            chunk_index INTEGER NOT NULL,
            page_number INTEGER,
            content TEXT NOT NULL,
            embedding VECTOR(384) NOT NULL,
            UNIQUE(document_id, chunk_index)
        ) ON COMMIT PRESERVE ROWS
    """)

    all_chunks = [
        (doc["id"], chunk_index, chunk["id"], chunk["text"])
        for doc in DATASET["documents"]
        for chunk_index, chunk in enumerate(doc["chunks"])
    ]
    vectors = embed([item[3] for item in all_chunks])

    cur.executemany(
        "INSERT INTO documents (id, filename) VALUES (%s, %s)",
        [(doc["id"], f'{doc["id"]}.txt') for doc in DATASET["documents"]],
    )
    cur.executemany(
        """INSERT INTO document_chunks
            (document_id, chunk_index, page_number, content, embedding)
            VALUES (%s, %s, NULL, %s, %s)""",
        [
            (doc_id, chunk_index, text, Vector(vector))
            for (doc_id, chunk_index, _chunk_id, text), vector in zip(all_chunks, vectors)
        ],
    )
    cur.execute("""
        CREATE INDEX benchmark_chunks_embedding_idx
        ON document_chunks USING hnsw (embedding vector_cosine_ops)
    """)
    # The fixture has only 60 chunks; keep HNSW candidate exploration large enough
    # that the candidate pool is not silently capped by the default ef_search.
    cur.execute("SET LOCAL hnsw.ef_search = 100")
    cur.execute("""
        CREATE INDEX benchmark_chunks_content_fts_idx
        ON document_chunks USING GIN (to_tsvector('english', content))
    """)

    chunk_key_by_doc_index = {
        (doc["id"], chunk_index): chunk["id"]
        for doc in DATASET["documents"]
        for chunk_index, chunk in enumerate(doc["chunks"])
    }
    cur.execute("SELECT id, document_id, chunk_index FROM document_chunks")
    chunk_lookup = {
        int(row[0]): {
            "document_id": str(row[1]),
            "chunk_key": chunk_key_by_doc_index[(str(row[1]), row[2])],
        }
        for row in cur.fetchall()
    }
    return len(DATASET["documents"]), len(all_chunks), chunk_lookup


def semantic_retrieve(cur, vector):
    cur.execute(SEMANTIC_SQL, (Vector(vector), CANDIDATE_K))
    return [
        {"chunk_id": int(row[0]), "document_id": str(row[1])}
        for row in cur.fetchall()
    ]


def unique_document_ranking(ranked_chunks):
    """Collapse chunk rankings to first occurrence of each parent document."""
    seen = set()
    ranked_documents = []
    for item in ranked_chunks:
        document_id = item["document_id"]
        if document_id not in seen:
            seen.add(document_id)
            ranked_documents.append(document_id)
    return ranked_documents


def measure():
    validate_dataset()
    docs = DATASET["documents"]
    queries = DATASET["queries"]

    model_started = time.perf_counter()
    embedding_model()
    model_load_seconds = time.perf_counter() - model_started

    reranker_started = time.perf_counter()
    cross_encoder_model()
    reranker_load_seconds = time.perf_counter() - reranker_started

    with db() as conn, conn.cursor() as cur:
        documents_inserted, chunks_inserted, chunk_lookup = create_isolated_benchmark_tables(cur)
        cur.execute("SHOW server_version")
        postgres_version = cur.fetchone()[0]

        prepared = []
        embedding_latencies = []
        for query in queries:
            started = time.perf_counter()
            retrieval_question = normalize_query_for_retrieval(query["question"])
            vector = embed([retrieval_question])[0]
            embedding_latencies.append(time.perf_counter() - started)
            semantic_retrieve(cur, vector)
            retrieve_with_cursor(cur, vector, retrieval_question, CANDIDATE_K)
            prepared.append((query, vector, retrieval_question))

        semantic_latencies = []
        hybrid_latencies = []
        semantic_chunk_metrics = []
        hybrid_chunk_metrics = []
        semantic_doc_metrics = []
        hybrid_doc_metrics = []
        reranked_chunk_metrics = []
        reranked_doc_metrics = []
        reranker_latencies = []
        per_query = []

        for query, vector, retrieval_question in prepared:
            semantic_samples = []
            hybrid_samples = []
            semantic_chunks = []
            hybrid_chunks = []

            for _ in range(REPEATS):
                started = time.perf_counter()
                semantic_chunks = semantic_retrieve(cur, vector)
                semantic_samples.append(time.perf_counter() - started)

                started = time.perf_counter()
                hybrid_results = retrieve_with_cursor(cur, vector, retrieval_question, CANDIDATE_K)
                hybrid_chunks = [
                    {"chunk_id": item["chunk_id"], "document_id": item["document_id"]}
                    for item in hybrid_results
                ]
                hybrid_samples.append(time.perf_counter() - started)

            semantic_latencies.extend(semantic_samples)
            hybrid_latencies.extend(hybrid_samples)

            rerank_samples = []
            reranked_results = []
            for _ in range(REPEATS):
                started = time.perf_counter()
                reranked_results = rerank_sources(
                    retrieval_question, hybrid_results, CANDIDATE_K
                )
                rerank_samples.append(time.perf_counter() - started)
            reranker_latencies.extend(rerank_samples)
            reranked_chunks = [
                {"chunk_id": item["chunk_id"], "document_id": item["document_id"]}
                for item in reranked_results
            ]

            semantic_chunk_ids = [chunk_lookup[item["chunk_id"]]["chunk_key"] for item in semantic_chunks]
            hybrid_chunk_ids = [chunk_lookup[item["chunk_id"]]["chunk_key"] for item in hybrid_chunks]
            reranked_chunk_ids = [chunk_lookup[item["chunk_id"]]["chunk_key"] for item in reranked_chunks]
            semantic_doc_ids = unique_document_ranking(semantic_chunks)
            hybrid_doc_ids = unique_document_ranking(hybrid_chunks)
            reranked_doc_ids = unique_document_ranking(reranked_chunks)

            semantic_chunk_result = evaluate_ranking(
                semantic_chunk_ids, query["relevant_chunk_ids"], CUTOFFS
            )
            hybrid_chunk_result = evaluate_ranking(
                hybrid_chunk_ids, query["relevant_chunk_ids"], CUTOFFS
            )
            semantic_doc_result = evaluate_ranking(
                semantic_doc_ids, query["relevant_document_ids"], CUTOFFS
            )
            hybrid_doc_result = evaluate_ranking(
                hybrid_doc_ids, query["relevant_document_ids"], CUTOFFS
            )
            reranked_chunk_result = evaluate_ranking(
                reranked_chunk_ids, query["relevant_chunk_ids"], CUTOFFS
            )
            reranked_doc_result = evaluate_ranking(
                reranked_doc_ids, query["relevant_document_ids"], CUTOFFS
            )

            semantic_chunk_metrics.append(semantic_chunk_result)
            hybrid_chunk_metrics.append(hybrid_chunk_result)
            reranked_chunk_metrics.append(reranked_chunk_result)
            semantic_doc_metrics.append(semantic_doc_result)
            hybrid_doc_metrics.append(hybrid_doc_result)
            reranked_doc_metrics.append(reranked_doc_result)

            per_query.append({
                "question": query["question"],
                "retrieval_question": retrieval_question,
                "semantic_first_relevant_chunk_rank": semantic_chunk_result["first_relevant_rank"],
                "hybrid_first_relevant_chunk_rank": hybrid_chunk_result["first_relevant_rank"],
                "semantic_first_relevant_document_rank": semantic_doc_result["first_relevant_rank"],
                "hybrid_first_relevant_document_rank": hybrid_doc_result["first_relevant_rank"],
                "reranked_first_relevant_chunk_rank": reranked_chunk_result["first_relevant_rank"],
                "reranked_first_relevant_document_rank": reranked_doc_result["first_relevant_rank"],
                "semantic_top_5_chunks": semantic_chunk_ids[:TOP_K],
                "hybrid_top_5_chunks": hybrid_chunk_ids[:TOP_K],
                "reranked_top_5_chunks": reranked_chunk_ids[:TOP_K],
                "semantic_top_5_documents": semantic_doc_ids[:TOP_K],
                "hybrid_top_5_documents": hybrid_doc_ids[:TOP_K],
                "reranked_top_5_documents": reranked_doc_ids[:TOP_K],
            })

    semantic_chunk_aggregate = mean_metrics(semantic_chunk_metrics, METRIC_NAMES)
    hybrid_chunk_aggregate = mean_metrics(hybrid_chunk_metrics, METRIC_NAMES)
    reranked_chunk_aggregate = mean_metrics(reranked_chunk_metrics, METRIC_NAMES)
    semantic_doc_aggregate = mean_metrics(semantic_doc_metrics, METRIC_NAMES)
    hybrid_doc_aggregate = mean_metrics(hybrid_doc_metrics, METRIC_NAMES)
    reranked_doc_aggregate = mean_metrics(reranked_doc_metrics, METRIC_NAMES)

    def metrics_payload(values):
        return {key: round(value, 4) for key, value in values.items()}

    return {
        "dataset_version": DATASET["version"],
        "model": DATASET.get("model", "sentence-transformers/all-MiniLM-L6-v2"),
        "postgres_version": postgres_version,
        "documents_loaded_into_temporary_tables": documents_inserted,
        "chunks_loaded_into_temporary_tables": chunks_inserted,
        "chunks_per_document": round(chunks_inserted / documents_inserted, 2),
        "queries": len(queries),
        "top_k": TOP_K,
        "candidate_k": CANDIDATE_K,
        "repeats_per_query": REPEATS,
        "chunk_ranking_metrics": {
            "semantic_only": metrics_payload(semantic_chunk_aggregate),
            "hybrid_rrf": metrics_payload(hybrid_chunk_aggregate),
            "hybrid_rrf_cross_encoder": metrics_payload(reranked_chunk_aggregate),
        },
        "document_ranking_metrics": {
            "semantic_only": metrics_payload(semantic_doc_aggregate),
            "hybrid_rrf": metrics_payload(hybrid_doc_aggregate),
            "hybrid_rrf_cross_encoder": metrics_payload(reranked_doc_aggregate),
        },
        "query_latency_ms": {
            "semantic_only_p50": round(percentile(semantic_latencies, 50) * 1000, 2),
            "semantic_only_p95": round(percentile(semantic_latencies, 95) * 1000, 2),
            "hybrid_rrf_p50": round(percentile(hybrid_latencies, 50) * 1000, 2),
            "hybrid_rrf_p95": round(percentile(hybrid_latencies, 95) * 1000, 2),
            "cross_encoder_rerank_p50": round(percentile(reranker_latencies, 50) * 1000, 2),
            "cross_encoder_rerank_p95": round(percentile(reranker_latencies, 95) * 1000, 2),
        },
        "reranker": {
            "model": RERANKER_MODEL,
            "model_load_seconds_cold": round(reranker_load_seconds, 4),
            "candidate_chunks_scored_per_query": CANDIDATE_K,
        },
        "embedding": {
            "model_load_seconds_cold": round(model_load_seconds, 4),
            "query_latency_ms_p50": round(percentile(embedding_latencies, 50) * 1000, 2),
            "query_latency_ms_p95": round(percentile(embedding_latencies, 95) * 1000, 2),
        },
        "per_query": per_query,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "safety_and_scope": (
            "Synthetic benchmark documents and chunks are inserted only into PostgreSQL "
            "temporary tables in this connection. Existing documents and persistent tables "
            "are not modified. SQL timings exclude query embedding and LLM generation. "
            "Chunk-level relevance labels target the answer-bearing core chunk; related "
            "chunks are hard negatives. Results are directional, not production accuracy."
        ),
    }


def main():
    report = measure()
    output = ROOT / "latest_postgres_results.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
