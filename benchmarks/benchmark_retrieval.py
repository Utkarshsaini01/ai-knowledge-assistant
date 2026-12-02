import json
import platform
import statistics
import time
from pathlib import Path

from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent
DATASET = json.loads((ROOT / "benchmark_dataset.json").read_text(encoding="utf-8"))
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 5


def percentile(values, p):
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1, max(0, round((p / 100) * (len(ordered) - 1))))
    return ordered[index]


def main():
    docs = DATASET["documents"]
    queries = DATASET["queries"]
    started = time.perf_counter()
    model = SentenceTransformer(MODEL_NAME)
    model_load_seconds = time.perf_counter() - started

    doc_vectors = model.encode([d["text"] for d in docs], normalize_embeddings=True)
    query_latencies = []
    hits = 0
    reciprocal_ranks = []

    for query in queries:
        started = time.perf_counter()
        vector = model.encode([query["question"]], normalize_embeddings=True)[0]
        scores = doc_vectors @ vector
        ranked = sorted(range(len(docs)), key=lambda i: float(scores[i]), reverse=True)
        query_latencies.append(time.perf_counter() - started)

        ranked_ids = [docs[i]["id"] for i in ranked]
        relevant = set(query["relevant_document_ids"])
        positions = [rank + 1 for rank, doc_id in enumerate(ranked_ids) if doc_id in relevant]
        if any(position <= TOP_K for position in positions):
            hits += 1
        reciprocal_ranks.append(1 / min(positions) if positions else 0.0)

    count = len(queries)
    report = {
        "dataset_version": DATASET["version"],
        "model": MODEL_NAME,
        "documents": len(docs),
        "queries": count,
        "recall_at_5": round(hits / count, 4) if count else 0,
        "mean_reciprocal_rank": round(statistics.mean(reciprocal_ranks), 4) if count else 0,
        "model_load_seconds_cold": round(model_load_seconds, 4),
        "query_embedding_latency_ms_p50": round(percentile(query_latencies, 50) * 1000, 2),
        "query_embedding_latency_ms_p95": round(percentile(query_latencies, 95) * 1000, 2),
        "environment": {"python": platform.python_version(), "platform": platform.platform()},
        "notes": "Synthetic corpus. Latency excludes database and LLM generation. Run more than once and report warm/cold behavior separately."
    }
    output = ROOT / "latest_results.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
