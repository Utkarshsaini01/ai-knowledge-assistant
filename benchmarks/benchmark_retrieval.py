import json
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKEND_ROOT = ROOT.parent / "backend"
sys.path.insert(0, str(BACKEND_ROOT))

from app.evaluation import evaluate_ranking, mean_metrics, percentile

from sentence_transformers import SentenceTransformer

DATASET = json.loads((ROOT / "benchmark_dataset.json").read_text(encoding="utf-8"))
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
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


def main():
    docs = DATASET["documents"]
    queries = DATASET["queries"]
    if not docs or not queries:
        raise ValueError("Benchmark dataset must contain documents and queries")

    document_ids = [doc["id"] for doc in docs]
    if len(document_ids) != len(set(document_ids)):
        raise ValueError("Benchmark document IDs must be unique")
    unknown_references = {
        doc_id
        for query in queries
        for doc_id in query["relevant_document_ids"]
        if doc_id not in set(document_ids)
    }
    if unknown_references:
        raise ValueError(f"Queries reference unknown document IDs: {sorted(unknown_references)}")

    started = time.perf_counter()
    model = SentenceTransformer(DATASET.get("model", MODEL_NAME))
    model_load_seconds = time.perf_counter() - started

    doc_vectors = model.encode(
        [doc["text"] for doc in docs],
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    query_latencies = []
    query_results = []

    for query in queries:
        started = time.perf_counter()
        vector = model.encode(
            [query["question"]],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        query_latencies.append(time.perf_counter() - started)

        scores = doc_vectors @ vector
        ranked_indices = sorted(
            range(len(docs)),
            key=lambda index: float(scores[index]),
            reverse=True,
        )
        ranked_ids = [docs[index]["id"] for index in ranked_indices]
        metrics = evaluate_ranking(
            ranked_ids,
            query["relevant_document_ids"],
            CUTOFFS,
        )
        query_results.append({
            "question": query["question"],
            "relevant_document_ids": query["relevant_document_ids"],
            "first_relevant_rank": metrics["first_relevant_rank"],
            "hit_at_5": bool(metrics["hit_rate_at_5"]),
            "metrics": metrics,
        })

    aggregate = mean_metrics(query_results_metrics := [
        result["metrics"] for result in query_results
    ], METRIC_NAMES)
    count = len(queries)
    report = {
        "dataset_version": DATASET["version"],
        "model": MODEL_NAME,
        "documents": len(docs),
        "queries": count,
        "ranking_metrics_macro_average": {
            key: round(value, 4) for key, value in aggregate.items()
        },
        "mean_reciprocal_rank": round(aggregate["reciprocal_rank"], 4),
        "recall_at_5": round(aggregate["recall_at_5"], 4),
        "model_load_seconds_cold": round(model_load_seconds, 4),
        "query_embedding_latency_ms_p50": round(percentile(query_latencies, 50) * 1000, 2),
        "query_embedding_latency_ms_p95": round(percentile(query_latencies, 95) * 1000, 2),
        "queries_missed_at_5": [
            result["question"] for result in query_results if not result["hit_at_5"]
        ],
        "per_query": query_results,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "notes": (
            "Synthetic corpus. Latency excludes database and LLM generation. "
            "Metrics are macro-averaged over queries. Run multiple times and "
            "record hardware before comparing model performance."
        ),
    }
    output = ROOT / "latest_results.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
