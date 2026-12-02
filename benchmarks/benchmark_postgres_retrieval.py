import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKEND_ROOT = ROOT.parent / "backend"
sys.path.insert(0, str(BACKEND_ROOT))

from pgvector import Vector

from app.main import db, embed, embedding_model, retrieve_with_cursor
from app.evaluation import evaluate_ranking, mean_metrics, percentile

DATASET = json.loads((ROOT / "benchmark_dataset.json").read_text(encoding="utf-8"))
TOP_K = 5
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
    SELECT d.id
    FROM document_chunks c
    JOIN documents d ON d.id = c.document_id
    ORDER BY c.embedding <=> %s
    LIMIT %s
"""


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

    model_vectors = embed([doc["text"] for doc in DATASET["documents"]])
    cur.executemany(
        "INSERT INTO documents (id, filename) VALUES (%s, %s)",
        [(doc["id"], f'{doc["id"]}.txt') for doc in DATASET["documents"]],
    )
    cur.executemany(
        """INSERT INTO document_chunks
            (document_id, chunk_index, page_number, content, embedding)
            VALUES (%s, 0, NULL, %s, %s)""",
        [
            (doc["id"], doc["text"], Vector(vector))
            for doc, vector in zip(DATASET["documents"], model_vectors)
        ],
    )
    cur.execute("""
        CREATE INDEX benchmark_chunks_embedding_idx
        ON document_chunks USING hnsw (embedding vector_cosine_ops)
    """)
    cur.execute("""
        CREATE INDEX benchmark_chunks_content_fts_idx
        ON document_chunks USING GIN (to_tsvector('english', content))
    """)
    return len(model_vectors)


def semantic_retrieve(cur, vector):
    cur.execute(SEMANTIC_SQL, (Vector(vector), TOP_K))
    return [str(row[0]) for row in cur.fetchall()]


def measure():
    docs = DATASET["documents"]
    queries = DATASET["queries"]
    if not docs or not queries:
        raise ValueError("Benchmark dataset must contain documents and queries")

    document_ids = {doc["id"] for doc in docs}
    unknown = {
        doc_id
        for query in queries
        for doc_id in query["relevant_document_ids"]
        if doc_id not in document_ids
    }
    if unknown:
        raise ValueError(f"Unknown relevant document IDs: {sorted(unknown)}")

    model_started = time.perf_counter()
    embedding_model()
    model_load_seconds = time.perf_counter() - model_started

    with db() as conn, conn.cursor() as cur:
        inserted = create_isolated_benchmark_tables(cur)
        cur.execute("SHOW server_version")
        postgres_version = cur.fetchone()[0]

        # Warm both SQL paths before collecting latency samples.
        prepared = []
        embedding_latencies = []
        for query in queries:
            started = time.perf_counter()
            vector = embed([query["question"]])[0]
            embedding_latencies.append(time.perf_counter() - started)
            semantic_retrieve(cur, vector)
            retrieve_with_cursor(cur, vector, query["question"], TOP_K)
            prepared.append((query, vector))

        semantic_latencies = []
        hybrid_latencies = []
        semantic_metrics = []
        hybrid_metrics = []
        per_query = []

        for query, vector in prepared:
            semantic_samples = []
            hybrid_samples = []
            semantic_ids = []
            hybrid_ids = []

            for _ in range(REPEATS):
                started = time.perf_counter()
                semantic_ids = semantic_retrieve(cur, vector)
                semantic_samples.append(time.perf_counter() - started)

                started = time.perf_counter()
                hybrid_results = retrieve_with_cursor(cur, vector, query["question"], TOP_K)
                hybrid_ids = [item["document_id"] for item in hybrid_results]
                hybrid_samples.append(time.perf_counter() - started)

            semantic_latencies.extend(semantic_samples)
            hybrid_latencies.extend(hybrid_samples)

            semantic_result = evaluate_ranking(
                semantic_ids, query["relevant_document_ids"], CUTOFFS
            )
            hybrid_result = evaluate_ranking(
                hybrid_ids, query["relevant_document_ids"], CUTOFFS
            )
            semantic_metrics.append(semantic_result)
            hybrid_metrics.append(hybrid_result)
            per_query.append({
                "question": query["question"],
                "semantic_first_relevant_rank": semantic_result["first_relevant_rank"],
                "hybrid_first_relevant_rank": hybrid_result["first_relevant_rank"],
                "semantic_hit_at_5": bool(semantic_result["hit_rate_at_5"]),
                "hybrid_hit_at_5": bool(hybrid_result["hit_rate_at_5"]),
                "semantic_top_5": semantic_ids,
                "hybrid_top_5": hybrid_ids,
            })

    semantic_aggregate = mean_metrics(semantic_metrics, METRIC_NAMES)
    hybrid_aggregate = mean_metrics(hybrid_metrics, METRIC_NAMES)

    return {
        "dataset_version": DATASET["version"],
        "model": DATASET.get("model", "sentence-transformers/all-MiniLM-L6-v2"),
        "postgres_version": postgres_version,
        "documents_loaded_into_temporary_tables": inserted,
        "queries": len(queries),
        "top_k": TOP_K,
        "repeats_per_query": REPEATS,
        "semantic_only": {
            "ranking_metrics_macro_average": {
                key: round(value, 4) for key, value in semantic_aggregate.items()
            },
            "query_latency_ms_p50": round(percentile(semantic_latencies, 50) * 1000, 2),
            "query_latency_ms_p95": round(percentile(semantic_latencies, 95) * 1000, 2),
        },
        "hybrid_rrf": {
            "ranking_metrics_macro_average": {
                key: round(value, 4) for key, value in hybrid_aggregate.items()
            },
            "query_latency_ms_p50": round(percentile(hybrid_latencies, 50) * 1000, 2),
            "query_latency_ms_p95": round(percentile(hybrid_latencies, 95) * 1000, 2),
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
            "Benchmark documents are inserted only into PostgreSQL temporary tables "
            "in this connection. Existing documents and persistent application tables "
            "are not modified. SQL timings exclude embedding and LLM generation. "
            "Synthetic corpus results are directional, not production accuracy."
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
