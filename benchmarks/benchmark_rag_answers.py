#!/usr/bin/env python3
"""Evaluate retrieval, answer facts, citations, and abstention end to end.

Run from the repository root after indexing samples/demo-handbook.txt:
    python benchmarks/benchmark_rag_answers.py

The runner reads indexed documents and calls the same embedding, retrieval,
reranking, and Ollama answer-generation functions as the API. It does not
create conversations or modify indexed documents.
"""
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app import main as rag  # noqa: E402
from app.evaluation import evaluate_rag_answer, mean_optional_metric, percentile  # noqa: E402

DATASET_PATH = Path(__file__).with_name("rag_answer_quality_dataset.json")


def indexed_filenames() -> list[str]:
    """Read indexed filenames without inserting or changing application data."""
    with rag.db() as conn, conn.cursor() as cur:
        cur.execute("SELECT DISTINCT filename FROM documents ORDER BY filename")
        return [row[0] for row in cur.fetchall()]


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def main() -> int:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    available_files = indexed_filenames()
    required_files = dataset["required_document_filenames"]
    missing_files = [name for name in required_files if name not in available_files]
    if missing_files:
        print("Required benchmark document(s) are not indexed:")
        for name in missing_files:
            print(f"  - {name}")
        print("\nRun python benchmarks/prepare_rag_eval_corpus.py from the repository root, then rerun this benchmark.")
        if available_files:
            print("\nCurrently indexed documents:")
            for name in available_files:
                print(f"  - {name}")
        return 2

    # This runner is a separate Python process from the API server, so the
    # API lifespan hook cannot warm its in-process Sentence Transformer caches.
    # Warm the exact same components before starting per-query latency timers.
    warmup_started = time.perf_counter()
    rag.warmup_local_models()
    warmup_ms = (time.perf_counter() - warmup_started) * 1000
    warmup_status = rag.get_model_warmup_status()
    print(
        f"Model warm-up: {warmup_status['status']} "
        f"({warmup_ms:.0f} ms; embedding={warmup_status['embedding']}, "
        f"reranker={warmup_status['reranker']}, ollama={warmup_status['ollama']})"
    )

    top_k = int(dataset.get("top_k", 5))
    candidate_k = int(dataset.get("candidate_k", max(20, top_k * 4)))
    query_results = []
    embedding_latencies = []
    retrieval_latencies = []
    reranking_latencies = []
    generation_latencies = []

    for case in dataset["cases"]:
        question = case["question"]
        retrieval_question = rag.normalize_query_for_retrieval(question)

        started = time.perf_counter()
        vector = rag.embed([retrieval_question])[0]
        embedding_ms = (time.perf_counter() - started) * 1000
        embedding_latencies.append(embedding_ms)

        started = time.perf_counter()
        candidates = rag.retrieve(vector, candidate_k, retrieval_question)
        retrieval_ms = (time.perf_counter() - started) * 1000
        retrieval_latencies.append(retrieval_ms)

        allowed_files = set(case.get("document_filenames", required_files))
        matching_candidates = [
            source for source in candidates if source["filename"] in allowed_files
        ]
        started = time.perf_counter()
        sources = rag.rerank_sources(retrieval_question, matching_candidates, top_k)
        reranking_ms = (time.perf_counter() - started) * 1000
        reranking_latencies.append(reranking_ms)

        started = time.perf_counter()
        answer = rag.answer_with_ollama(question, sources)
        generation_ms = (time.perf_counter() - started) * 1000
        generation_latencies.append(generation_ms)

        evaluation = evaluate_rag_answer(
            answer=answer,
            sources=sources,
            expected_facts=case.get("expected_facts", []),
            unsupported_facts=case.get("unsupported_facts", []),
            abstention_markers=case.get("abstention_markers", []),
        )
        item = {
            "id": case["id"],
            "question": question,
            "answer": answer,
            "source_filenames": [source["filename"] for source in sources],
            "source_snippets": [source["snippet"] for source in sources],
            "candidate_count": len(candidates),
            "matching_candidate_count": len(matching_candidates),
            "latency_ms": {
                "embedding": round(embedding_ms, 2),
                "retrieval": round(retrieval_ms, 2),
                "reranking": round(reranking_ms, 2),
                "generation": round(generation_ms, 2),
                "total": round(embedding_ms + retrieval_ms + reranking_ms + generation_ms, 2),
            },
            "evaluation": evaluation,
        }
        query_results.append(item)
        print(
            f"[{case['id']}] recall={evaluation['answer_recall']} "
            f"grounded={evaluation['grounded_fact_rate']:.2f} "
            f"unsupported={evaluation['unsupported_fact_count']} "
            f"citations={evaluation['citation_count']} "
            f"total={item['latency_ms']['total']:.0f} ms"
        )

    evaluations = [item["evaluation"] for item in query_results]
    answerable = [item for item in evaluations if item["answer_recall"] is not None]
    citation_cases = [item for item in evaluations if item["citation_count"] > 0]
    abstention_cases = [item for item in evaluations if item["abstention_correct"] is not None]
    totals = {
        "case_count": len(query_results),
        "answerable_case_count": len(answerable),
        "unanswerable_case_count": len(abstention_cases),
        "answer_recall": mean_optional_metric(evaluations, "answer_recall"),
        "grounded_fact_rate": mean([item["grounded_fact_rate"] for item in answerable]),
        "unsupported_fact_rate": mean([item["unsupported_fact_rate"] for item in evaluations]),
        "citation_validity": mean([item["citation_validity"] for item in citation_cases]),
        "citation_precision": mean([item["citation_precision"] for item in citation_cases]),
        "abstention_accuracy": mean([float(item["abstention_correct"]) for item in abstention_cases]),
        "queries_with_sources": sum(bool(item["source_filenames"]) for item in query_results),
        "queries_without_sources": sum(not item["source_filenames"] for item in query_results),
        "invalid_citation_count": sum(item["invalid_citation_count"] for item in evaluations),
        "unsupported_fact_match_count": sum(item["unsupported_fact_count"] for item in evaluations),
    }
    latency = {
        "model_warmup_ms": round(warmup_ms, 2),
        "embedding_p50": round(percentile(embedding_latencies, 50), 2),
        "embedding_p95": round(percentile(embedding_latencies, 95), 2),
        "retrieval_p50": round(percentile(retrieval_latencies, 50), 2),
        "retrieval_p95": round(percentile(retrieval_latencies, 95), 2),
        "reranking_p50": round(percentile(reranking_latencies, 50), 2),
        "reranking_p95": round(percentile(reranking_latencies, 95), 2),
        "generation_p50": round(percentile(generation_latencies, 50), 2),
        "generation_p95": round(percentile(generation_latencies, 95), 2),
        "total_p50": round(percentile([item["latency_ms"]["total"] for item in query_results], 50), 2),
        "total_p95": round(percentile([item["latency_ms"]["total"] for item in query_results], 95), 2),
    }
    report = {
        "dataset_version": dataset["version"],
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "models": {
            "embedding": rag.EMBEDDING_MODEL,
            "reranker": rag.RERANKER_MODEL,
            "generation": rag.OLLAMA_MODEL,
        },
        "indexed_documents": available_files,
        "top_k": top_k,
        "candidate_k": candidate_k,
        "metrics": totals,
        "latency_ms": latency,
        "model_warmup": warmup_status,
        "per_query": query_results,
        "scoring_note": (
            "Deterministic lexical answer/evidence markers and citation-ID checks. "
            "This is a regression signal, not semantic truth evaluation or production accuracy."
        ),
        "safety_and_scope": (
            "Reads indexed document metadata and chunks only. Does not upload, insert, update, "
            "delete, or reset documents, conversations, or persistent application tables. "
            "It invokes local embedding, retrieval, reranking, and Ollama generation."
        ),
    }
    output = Path(os.getenv("RAG_EVAL_OUTPUT", ROOT / "rag_answer_quality_results.json"))
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\nAggregate metrics:")
    print(json.dumps(totals, indent=2))
    print(f"\nReport written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
